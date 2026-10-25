@testable import CloudLLMCore
import Foundation
import XCTest

final class GatewayParsingTests: XCTestCase {
    func testParsesHeadAndWaitsForTheWholeBody() throws {
        let partial = Data("POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: 127.0.0.1:18080\r\nContent-Length: 10\r\n\r\n12345".utf8)
        let head = try XCTUnwrap(try HTTPHead.parse(partial))
        XCTAssertEqual(head.method, "POST")
        XCTAssertEqual(head.path, "/v1/chat/completions")
        XCTAssertEqual(head.header("content-length"), "10")
        XCTAssertNil(try head.body(in: partial))
        XCTAssertEqual(try head.body(in: partial + Data("67890".utf8)), Data("1234567890".utf8))
        XCTAssertNil(try HTTPHead.parse(Data("GET / HTTP/1.1\r\nHost: x".utf8)))
        XCTAssertThrowsError(try HTTPHead.parse(Data("garbage\r\n\r\n".utf8)))
    }

    func testDecodesChunkedBodies() throws {
        let body = Data("4\r\nWiki\r\n6;ext=1\r\npedia \r\nE\r\nin \r\n\r\nchunks.\r\n0\r\n\r\n".utf8)
        XCTAssertEqual(try HTTPHead.decodeChunked(body), Data("Wikipedia in \r\n\r\nchunks.".utf8))
        XCTAssertNil(try HTTPHead.decodeChunked(Data("4\r\nWi".utf8)))
        XCTAssertNil(try HTTPHead.decodeChunked(Data("4\r\nWiki\r\n0\r\n".utf8)))
    }

    func testOnlyThisMacMayUseIt() {
        XCTAssertTrue(Gateway.hostAllowed("127.0.0.1:18080"))
        XCTAssertTrue(Gateway.hostAllowed("localhost:18080"))
        XCTAssertTrue(Gateway.hostAllowed("[::1]:18080"))
        XCTAssertTrue(Gateway.hostAllowed(nil))
        XCTAssertFalse(Gateway.hostAllowed("evil.example:18080"))
        XCTAssertFalse(Gateway.hostAllowed("127.0.0.1.evil.example"))

        XCTAssertTrue(Gateway.isLocalOrigin("http://localhost:5173"))
        XCTAssertTrue(Gateway.isLocalOrigin("http://127.0.0.1:3000"))
        XCTAssertTrue(Gateway.isLocalOrigin("tauri://localhost"))
        XCTAssertTrue(Gateway.isLocalOrigin("http://app.localhost"))
        XCTAssertFalse(Gateway.isLocalOrigin("https://evil.example"))
        XCTAssertFalse(Gateway.isLocalOrigin("http://localhost.evil.example"))
        XCTAssertFalse(Gateway.isLocalOrigin("null"))
    }

    func testReplacingTheModelKeepsEverythingElse() throws {
        let body = Data(#"{"model":"qwen38-strata-light","temperature":0.7,"max_tokens":5,"stream":true,"messages":[{"role":"user","content":"こんにちは / \"x\""}]}"#.utf8)
        XCTAssertEqual(Gateway.requestedModel(in: body), "qwen38-strata-light")
        let out = try XCTUnwrap(Gateway.replacingModel(in: body, with: "qwen3.8-flash-next"))
        let a = try XCTUnwrap(JSONSerialization.jsonObject(with: body) as? NSDictionary).mutableCopy() as! NSMutableDictionary
        a["model"] = "qwen3.8-flash-next"
        XCTAssertEqual(try JSONSerialization.jsonObject(with: out) as? NSDictionary, a)
        XCTAssertTrue(String(decoding: out, as: UTF8.self).contains("\"temperature\":0.7"))
    }

    func testAVariantsFieldsWinOverTheClients() throws {
        let body = Data(#"{"model":"qwen38-strata-light-uncensored","experimental_speed_projection":false,"messages":[]}"#.utf8)
        let out = try XCTUnwrap(Gateway.replacingModel(in: body, with: "qwen3.8-flash-next",
                                                       adding: ["experimental_speed_projection": .bool(true)]))
        let obj = try XCTUnwrap(JSONSerialization.jsonObject(with: out) as? [String: Any])
        XCTAssertEqual(obj["model"] as? String, "qwen3.8-flash-next")
        XCTAssertEqual(obj["experimental_speed_projection"] as? Bool, true)
        XCTAssertEqual((obj["messages"] as? [Any])?.count, 0)
    }

    func testResponseHeadClosesAndCarriesCORS() {
        let head = Data("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: keep-alive\r\nAccess-Control-Allow-Origin: *\r\n\r\n".utf8)
        let out = String(decoding: Gateway.rewriteResponseHead(head, origin: "http://localhost:5173"), as: UTF8.self)
        XCTAssertTrue(out.hasPrefix("HTTP/1.1 200 OK\r\n"))
        XCTAssertTrue(out.hasSuffix("\r\n\r\n"))
        XCTAssertTrue(out.contains("Connection: close"))
        XCTAssertFalse(out.contains("keep-alive"))
        XCTAssertTrue(out.contains("Access-Control-Allow-Origin: http://localhost:5173"))
        XCTAssertFalse(out.contains("Access-Control-Allow-Origin: *"))
    }
}

/// The gateway between a real client and a fake model server, over real sockets.
final class GatewayRelayTests: XCTestCase {
    var upstream: FakeUpstream!
    var gateway: Gateway!
    var port = 0

    override func setUpWithError() throws {
        upstream = try FakeUpstream()
        port = try freePort()
        let upPort = upstream.port
        let closed = try freePort()
        gateway = Gateway(port: port, apiKey: nil, handlers: GatewayHandlers(
            models: { [GatewayModel(id: "m1", name: "Model 1", state: "ready"),
                       GatewayModel(id: "m2", name: "Model 2", state: "starting")] },
            route: { name in
                switch name {
                case "m1": return .forward(port: upPort, model: "served-1")
                case "down": return .forward(port: closed, model: "x")
                default: return .refuse(status: 503, code: "model_starting", message: "起動しています", retryAfter: 30)
                }
            }))
        try gateway.start()
    }

    override func tearDown() {
        gateway.stop()
        upstream.stop()
    }

    func testStreamsTheAnswerAndRenamesTheModel() async throws {
        var req = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/chat/completions")!)
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        req.httpBody = Data(#"{"model":"m1","stream":true,"messages":[{"role":"user","content":"hi"}]}"#.utf8)
        let (bytes, response) = try await URLSession.shared.bytes(for: req)
        XCTAssertEqual((response as? HTTPURLResponse)?.statusCode, 200)
        var lines: [String] = []
        for try await line in bytes.lines where !line.isEmpty { lines.append(line) }
        XCTAssertEqual(lines, ["data: {\"n\":1}", "data: {\"n\":2}", "data: [DONE]"])

        let seen = try XCTUnwrap(upstream.lastRequest)
        XCTAssertTrue(seen.contains("POST /v1/chat/completions HTTP/1.1\r\n"), seen)
        XCTAssertTrue(seen.contains("Host: 127.0.0.1:\(upstream.port)\r\n"), seen)
        XCTAssertTrue(seen.contains("Connection: close\r\n"), seen)
        XCTAssertTrue(seen.contains("\"model\":\"served-1\""), seen)
        XCTAssertTrue(seen.contains("\"stream\":true"), seen)
    }

    func testRefusesWithAnOpenAIError() async throws {
        let (status, head, body) = try rawRequest(port, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\n"
                                                   + "Content-Type: application/json\r\n", body: #"{"model":"m2"}"#)
        XCTAssertEqual(status, 503)
        XCTAssertTrue(head.contains("Retry-After: 30"), head)
        let err = try XCTUnwrap((try JSONSerialization.jsonObject(with: Data(body.utf8)) as? [String: Any])?["error"] as? [String: Any])
        XCTAssertEqual(err["code"] as? String, "model_starting")
        XCTAssertEqual(err["message"] as? String, "起動しています")
    }

    func testListsModels() throws {
        let (status, _, body) = try rawRequest(port, "GET /v1/models HTTP/1.1\r\nHost: localhost:\(port)\r\n\r\n")
        XCTAssertEqual(status, 200)
        let data = try XCTUnwrap((try JSONSerialization.jsonObject(with: Data(body.utf8)) as? [String: Any])?["data"] as? [[String: Any]])
        XCTAssertEqual(data.map { $0["id"] as? String }, ["m1", "m2"])
        XCTAssertEqual(data.last?["status"] as? String, "starting")
    }

    func testRefusesOtherSitesAndRebinding() throws {
        let page = try rawRequest(port, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\n"
                                      + "Origin: https://evil.example\r\nContent-Type: text/plain\r\n", body: #"{"model":"m2"}"#)
        XCTAssertEqual(page.status, 403)
        XCTAssertFalse(page.head.contains("Access-Control-Allow-Origin"))
        let rebound = try rawRequest(port, "GET /v1/models HTTP/1.1\r\nHost: evil.example:\(port)\r\n\r\n")
        XCTAssertEqual(rebound.status, 403)
        XCTAssertNil(upstream.lastRequest)
    }

    func testAnswersPreflightFromLocalPages() throws {
        let r = try rawRequest(port, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\n"
                                   + "Origin: http://localhost:5173\r\nAccess-Control-Request-Method: POST\r\n"
                                   + "Access-Control-Request-Headers: authorization, content-type\r\n\r\n")
        XCTAssertEqual(r.status, 204)
        XCTAssertTrue(r.head.contains("Access-Control-Allow-Origin: http://localhost:5173"), r.head)
        XCTAssertTrue(r.head.contains("Access-Control-Allow-Headers: authorization, content-type"), r.head)
    }

    func testSaysSoWhenTheRunIsUnreachable() throws {
        let r = try rawRequest(port, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\n",
                               body: #"{"model":"down"}"#)
        XCTAssertEqual(r.status, 502)
        XCTAssertTrue(r.body.contains("upstream_unreachable"), r.body)
    }

    func testRequiresTheAPIKeyWhenOneIsSet() throws {
        let keyPort = try freePort()
        let g = Gateway(port: keyPort, apiKey: "secret", handlers: GatewayHandlers(models: { [] }, route: { _ in
            .refuse(status: 503, code: "x", message: "x", retryAfter: nil)
        }))
        try g.start()
        defer { g.stop() }
        XCTAssertEqual(try rawRequest(keyPort, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").status, 401)
        XCTAssertEqual(try rawRequest(keyPort, "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nAuthorization: Bearer secret\r\n\r\n").status, 200)
    }
}

// MARK: - helpers

/// A port nothing listens on right now.
func freePort() throws -> Int {
    let fd = socket(AF_INET, SOCK_STREAM, 0)
    defer { close(fd) }
    var addr = sockaddr_in()
    addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_port = 0
    addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
    var len = socklen_t(MemoryLayout<sockaddr_in>.size)
    let ok = withUnsafeMutablePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { p in
            bind(fd, p, len) == 0 && getsockname(fd, p, &len) == 0
        }
    }
    guard ok else { throw CloudLLMError("no free port") }
    return Int(UInt16(bigEndian: addr.sin_port))
}

func connectTo(_ port: Int) throws -> Int32 {
    let fd = socket(AF_INET, SOCK_STREAM, 0)
    var tv = timeval(tv_sec: 10, tv_usec: 0)
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
    var addr = sockaddr_in()
    addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_port = in_port_t(UInt16(port).bigEndian)
    addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
    let rc = withUnsafePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
    }
    guard rc == 0 else { close(fd); throw CloudLLMError("connect failed") }
    return fd
}

func readAll(_ fd: Int32) -> Data {
    var out = Data()
    var buf = [UInt8](repeating: 0, count: 65536)
    while true {
        let n = recv(fd, &buf, buf.count, 0)
        if n <= 0 { break }
        out.append(buf, count: n)
    }
    return out
}

/// Send one raw request and read the answer until the gateway closes the connection. With a body, `text` is the
/// request line and headers without the blank line, and Content-Length is added.
func rawRequest(_ port: Int, _ text: String, body: String? = nil) throws -> (status: Int, head: String, body: String) {
    let fd = try connectTo(port)
    defer { close(fd) }
    let bytes = Array((body.map { text + "Content-Length: \(Array($0.utf8).count)\r\n\r\n" + $0 } ?? text).utf8)
    _ = bytes.withUnsafeBytes { send(fd, $0.baseAddress, bytes.count, 0) }
    let reply = String(decoding: readAll(fd), as: UTF8.self)
    let parts = reply.components(separatedBy: "\r\n\r\n")
    let head = parts.first ?? ""
    let status = Int(head.split(separator: " ").dropFirst().first ?? "") ?? 0
    return (status, head, parts.dropFirst().joined(separator: "\r\n\r\n"))
}

/// A model server that answers every request with a chunked event stream, one connection at a time.
final class FakeUpstream: @unchecked Sendable {
    let port: Int
    private let fd: Int32
    private let lock = NSLock()
    private var _lastRequest: String?
    var lastRequest: String? { lock.withLock { _lastRequest } }

    init() throws {
        port = try freePort()
        fd = socket(AF_INET, SOCK_STREAM, 0)
        var on: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, socklen_t(MemoryLayout<Int32>.size))
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = in_port_t(UInt16(port).bigEndian)
        addr.sin_addr = in_addr(s_addr: inet_addr("127.0.0.1"))
        let rc = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) }
        }
        guard rc == 0, listen(fd, 8) == 0 else { throw CloudLLMError("fake upstream could not listen") }
        let fd = self.fd
        Thread.detachNewThread { [weak self] in
            while true {
                let c = accept(fd, nil, nil)
                if c < 0 { return }
                self?.serve(c)
            }
        }
    }

    private func serve(_ c: Int32) {
        defer { close(c) }
        var data = Data()
        var buf = [UInt8](repeating: 0, count: 65536)
        while true {
            if let head = try? HTTPHead.parse(data), (try? head.body(in: data)) != nil { break }
            let n = recv(c, &buf, buf.count, 0)
            if n <= 0 { return }
            data.append(buf, count: n)
        }
        lock.withLock { _lastRequest = String(decoding: data, as: UTF8.self) }
        func write(_ s: String) {
            let b = Array(s.utf8)
            _ = b.withUnsafeBytes { send(c, $0.baseAddress, b.count, 0) }
        }
        func chunk(_ s: String) { write(String(Array(s.utf8).count, radix: 16) + "\r\n" + s + "\r\n") }
        write("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
        for event in ["data: {\"n\":1}\n\n", "data: {\"n\":2}\n\n", "data: [DONE]\n\n"] {
            chunk(event)
            usleep(50_000)
        }
        write("0\r\n\r\n")
    }

    func stop() {
        shutdown(fd, SHUT_RDWR)
        close(fd)
    }
}
