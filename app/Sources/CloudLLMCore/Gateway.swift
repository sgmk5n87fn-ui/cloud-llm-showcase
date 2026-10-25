import Foundation
import Network

/// A model the gateway can serve, as `/v1/models` lists it.
public struct GatewayModel: Sendable, Equatable {
    /// The name clients put in "model": the recipe's id.
    public var id: String
    public var name: String
    /// "ready", "starting", "stopped" or "failed".
    public var state: String

    public init(id: String, name: String, state: String) {
        self.id = id
        self.name = name
        self.state = state
    }
}

/// Where the gateway sends one request.
public enum GatewayRoute: Sendable, Equatable {
    /// To a run's port forward on this Mac, with `model` (the engine's own name) and `fields` put in the request.
    case forward(port: Int, model: String, fields: [String: JSONValue] = [:])
    /// Nowhere: answer with an OpenAI-style error.
    case refuse(status: Int, code: String, message: String, retryAfter: Int?)
}

public struct GatewayHandlers: Sendable {
    public var models: @Sendable () async -> [GatewayModel]
    /// The route for a request's "model" (nil when the request names none).
    public var route: @Sendable (String?) async -> GatewayRoute

    public init(models: @escaping @Sendable () async -> [GatewayModel],
                route: @escaping @Sendable (String?) async -> GatewayRoute) {
        self.models = models
        self.route = route
    }
}

/// One OpenAI-compatible endpoint on 127.0.0.1 for every recipe.
///
/// A request goes to the run of the recipe its "model" names, through that run's SSH port forward, so a client
/// switches models by name alone. A request for a model that is not running gets an error that says why (and the
/// handlers may start the model). Each request gets its own connection to the run, and both connections close when
/// the answer ends, so a streamed answer passes through byte for byte without being parsed.
///
/// Only this Mac can reach it, and web pages are refused unless they come from this Mac too: a request can start a
/// VM, so a page on the internet must not be able to send one.
public final class Gateway: @unchecked Sendable {
    public let port: Int
    let apiKey: String?
    let handlers: GatewayHandlers
    let queue = DispatchQueue(label: "local.cloudllm.gateway")
    private var listener: NWListener?
    private var connections: [ObjectIdentifier: GatewayConnection] = [:]      // on `queue` only

    static let maxHeadBytes = 64 * 1024
    static let maxBodyBytes = 64 * 1024 * 1024

    public init(port: Int, apiKey: String?, handlers: GatewayHandlers) {
        self.port = port
        self.apiKey = (apiKey?.isEmpty == false) ? apiKey : nil
        self.handlers = handlers
    }

    /// Start listening on 127.0.0.1; returns once it listens. `onProblem` hears about a listener that fails later.
    public func start(onProblem: @escaping @Sendable (String) -> Void = { _ in }) throws {
        guard (1...65535).contains(port), let nwPort = NWEndpoint.Port(rawValue: UInt16(port)) else {
            throw CloudLLMError("まとめURLのポート番号が正しくありません: \(port)")
        }
        guard localPortIsFree(port) else {
            throw CloudLLMError("まとめURLのポート\(port)はほかのアプリが使っています。設定で別のポートにしてください")
        }
        let params = NWParameters.tcp
        params.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: nwPort)
        params.allowLocalEndpointReuse = true
        let l = try NWListener(using: params)
        l.newConnectionHandler = { [weak self] conn in self?.accept(conn) }
        final class Outcome: @unchecked Sendable {             // written on `queue` before the semaphore is signalled
            var settled = false
            var failure: String?
        }
        let outcome = Outcome()
        let settled = DispatchSemaphore(value: 0)
        l.stateUpdateHandler = { state in
            switch state {
            case .ready where !outcome.settled:
                outcome.settled = true
                settled.signal()
            case .failed(let e):
                if outcome.settled {
                    onProblem("まとめURLの受付が止まりました: \(e.localizedDescription)")
                } else {
                    outcome.settled = true
                    outcome.failure = e.localizedDescription
                    settled.signal()
                }
            default:
                break
            }
        }
        l.start(queue: queue)
        if settled.wait(timeout: .now() + 5) == .timedOut || outcome.failure != nil {
            l.cancel()
            throw CloudLLMError("まとめURL（ポート\(port)）を開けませんでした\(outcome.failure.map { ": \($0)" } ?? "")")
        }
        listener = l
    }

    public func stop() {
        queue.sync {
            listener?.cancel()
            listener = nil
            let open = connections.values
            connections = [:]
            for c in open { c.close() }
        }
    }

    private func accept(_ conn: NWConnection) {
        let c = GatewayConnection(client: conn, gateway: self)
        connections[ObjectIdentifier(c)] = c
        c.start()
    }

    func remove(_ c: GatewayConnection) { connections[ObjectIdentifier(c)] = nil }

    // MARK: - request rules

    /// Whether the Host header names this Mac. Any other name reaching 127.0.0.1 means DNS rebinding.
    static func hostAllowed(_ host: String?) -> Bool {
        guard let host = host?.lowercased(), !host.isEmpty else { return true }      // HTTP/1.0 may send none
        let name: String
        if host.hasPrefix("[") {
            name = String(host.prefix { $0 != "]" }) + "]"
        } else {
            name = String(host.split(separator: ":", maxSplits: 1).first ?? "")
        }
        return ["localhost", "127.0.0.1", "[::1]"].contains(name)
    }

    /// Whether a web page at `origin` may use the gateway: only pages served from this Mac. "null" (a file or a
    /// sandboxed frame, which any site can make) is refused too.
    static func isLocalOrigin(_ origin: String) -> Bool {
        guard let host = URL(string: origin)?.host?.lowercased() else { return false }
        return host == "localhost" || host == "127.0.0.1" || host == "::1" || host == "[::1]"
            || host.hasSuffix(".localhost")
    }

    /// The "model" a JSON request body names.
    static func requestedModel(in body: Data) -> String? {
        guard !body.isEmpty, let obj = try? JSONSerialization.jsonObject(with: body) as? [String: Any] else { return nil }
        return obj["model"] as? String
    }

    /// The body with its "model" replaced, `fields` set, and everything else kept.
    static func replacingModel(in body: Data, with model: String, adding fields: [String: JSONValue] = [:]) -> Data? {
        guard case .object(var obj)? = try? JSONDecoder().decode(JSONValue.self, from: body) else { return nil }
        obj["model"] = .string(model)
        obj.merge(fields) { _, new in new }
        let enc = JSONEncoder()
        enc.outputFormatting = [.withoutEscapingSlashes]
        return try? enc.encode(JSONValue.object(obj))
    }

    // MARK: - HTTP pieces

    /// The request as the run gets it: its own Host, the body's real length, and no keep-alive.
    static func upstreamHead(_ head: HTTPHead, port: Int, bodyLength: Int) -> Data {
        let dropped: Set<String> = ["host", "content-length", "transfer-encoding", "connection", "keep-alive",
                                    "proxy-connection", "expect", "upgrade", "te", "origin"]
        var text = "\(head.method) \(head.target) HTTP/1.1\r\nHost: 127.0.0.1:\(port)\r\n"
        for (name, value) in head.headers where !dropped.contains(name.lowercased()) { text += "\(name): \(value)\r\n" }
        text += "Content-Length: \(bodyLength)\r\nConnection: close\r\n\r\n"
        return Data(text.utf8)
    }

    /// The run's response head (through its blank line) with "Connection: close" and, for a local web page, the
    /// gateway's CORS headers in place of the run's.
    static func rewriteResponseHead(_ head: Data, origin: String?) -> Data {
        var lines = String(decoding: head, as: UTF8.self).components(separatedBy: "\r\n").filter { !$0.isEmpty }
        guard !lines.isEmpty else { return head }
        let statusLine = lines.removeFirst()
        lines = lines.filter { line in
            let name = line.split(separator: ":", maxSplits: 1).first?.trimmingCharacters(in: .whitespaces).lowercased() ?? ""
            return name != "connection" && name != "keep-alive" && !(origin != nil && name.hasPrefix("access-control-"))
        }
        lines.append("Connection: close")
        if let origin { lines += corsHeaders(origin).map { "\($0.0): \($0.1)" } }
        return Data((([statusLine] + lines).joined(separator: "\r\n") + "\r\n\r\n").utf8)
    }

    static func corsHeaders(_ origin: String) -> [(String, String)] {
        [("Access-Control-Allow-Origin", origin), ("Vary", "Origin")]
    }

    static func response(status: Int, headers: [(String, String)], body: Data) -> Data {
        var text = "HTTP/1.1 \(status) \(reason(status))\r\n"
        for (name, value) in headers { text += "\(name): \(value)\r\n" }
        text += "Content-Length: \(body.count)\r\nConnection: close\r\n\r\n"
        return Data(text.utf8) + body
    }

    static func reason(_ status: Int) -> String {
        switch status {
        case 200: return "OK"
        case 204: return "No Content"
        case 400: return "Bad Request"
        case 401: return "Unauthorized"
        case 403: return "Forbidden"
        case 404: return "Not Found"
        case 409: return "Conflict"
        case 413: return "Payload Too Large"
        case 431: return "Request Header Fields Too Large"
        case 502: return "Bad Gateway"
        case 503: return "Service Unavailable"
        default: return "Status \(status)"
        }
    }
}

struct HTTPError: Error {
    let status: Int
    let code: String
    let message: String
}

/// A request line and its headers.
struct HTTPHead {
    var method: String
    var target: String
    var headers: [(name: String, value: String)]
    /// Bytes from the start of the request through the blank line after the headers.
    var length: Int

    func header(_ name: String) -> String? {
        headers.first { $0.name.caseInsensitiveCompare(name) == .orderedSame }?.value
    }

    var path: String { String(target.split(separator: "?", maxSplits: 1, omittingEmptySubsequences: false).first ?? "") }

    /// The head at the start of `data`, or nil until all of it has arrived.
    static func parse(_ data: Data) throws -> HTTPHead? {
        guard let end = data.range(of: Data("\r\n\r\n".utf8)) else {
            if data.count > Gateway.maxHeadBytes {
                throw HTTPError(status: 431, code: "request_too_large", message: "リクエストのヘッダーが大きすぎます")
            }
            return nil
        }
        var lines = String(decoding: data[data.startIndex..<end.lowerBound], as: UTF8.self).components(separatedBy: "\r\n")
        let parts = lines.removeFirst().split(separator: " ")
        guard parts.count == 3, parts[2].hasPrefix("HTTP/1.") else {
            throw HTTPError(status: 400, code: "bad_request", message: "HTTPのリクエストとして読めません")
        }
        var headers: [(name: String, value: String)] = []
        for line in lines where !line.isEmpty {
            guard let colon = line.firstIndex(of: ":") else {
                throw HTTPError(status: 400, code: "bad_request", message: "ヘッダーを読めません: \(line.prefix(80))")
            }
            headers.append((String(line[..<colon]).trimmingCharacters(in: .whitespaces),
                            String(line[line.index(after: colon)...]).trimmingCharacters(in: .whitespaces)))
        }
        return HTTPHead(method: String(parts[0]), target: String(parts[1]), headers: headers,
                        length: data.distance(from: data.startIndex, to: end.upperBound))
    }

    /// The body that follows the head in `data`, or nil until all of it has arrived.
    func body(in data: Data) throws -> Data? {
        let rest = Data(data.dropFirst(length))
        if header("Transfer-Encoding")?.lowercased().contains("chunked") == true {
            return try HTTPHead.decodeChunked(rest)
        }
        guard let length = Int(header("Content-Length") ?? "0"), length >= 0 else {
            throw HTTPError(status: 400, code: "bad_request", message: "Content-Lengthを読めません")
        }
        guard length <= Gateway.maxBodyBytes else {
            throw HTTPError(status: 413, code: "request_too_large", message: "リクエストが大きすぎます")
        }
        return rest.count >= length ? Data(rest.prefix(length)) : nil
    }

    /// A chunked body decoded, or nil while it is incomplete.
    static func decodeChunked(_ data: Data) throws -> Data? {
        let crlf = Data("\r\n".utf8)
        var out = Data()
        var i = data.startIndex
        while true {
            guard let lineEnd = data.range(of: crlf, in: i..<data.endIndex) else { return nil }
            let sizeText = String(decoding: data[i..<lineEnd.lowerBound], as: UTF8.self)
                .split(separator: ";").first.map { $0.trimmingCharacters(in: .whitespaces) } ?? ""
            guard let size = Int(sizeText, radix: 16), size >= 0 else {
                throw HTTPError(status: 400, code: "bad_request", message: "chunkedの本文を読めません")
            }
            i = lineEnd.upperBound
            if size == 0 {
                while true {                                   // trailers, then a blank line
                    guard let end = data.range(of: crlf, in: i..<data.endIndex) else { return nil }
                    if end.lowerBound == i { return out }
                    i = end.upperBound
                }
            }
            guard data.distance(from: i, to: data.endIndex) >= size + 2 else { return nil }
            out.append(data[i..<data.index(i, offsetBy: size)])
            guard out.count <= Gateway.maxBodyBytes else {
                throw HTTPError(status: 413, code: "request_too_large", message: "リクエストが大きすぎます")
            }
            i = data.index(i, offsetBy: size + 2)
        }
    }
}

/// One client connection: read a request, answer it or pass it to a run, then close. Used on the gateway's queue.
final class GatewayConnection: @unchecked Sendable {
    private let client: NWConnection
    private weak var gateway: Gateway?
    private let queue: DispatchQueue
    private var buffer = Data()
    private var head: HTTPHead?
    private var sentContinue = false
    private var origin: String?
    private var upstream: NWConnection?
    private var upstreamConnected = false
    private var responseHead = Data()
    private var responseStarted = false
    private var done = false

    init(client: NWConnection, gateway: Gateway) {
        self.client = client
        self.gateway = gateway
        self.queue = gateway.queue
    }

    func start() {
        client.stateUpdateHandler = { [weak self] state in
            switch state {
            case .failed, .cancelled: self?.close()
            default: break
            }
        }
        client.start(queue: queue)
        receiveRequest()
    }

    func close() {
        guard !done else { return }
        done = true
        upstream?.cancel()
        upstream = nil
        client.cancel()
        gateway?.remove(self)
    }

    // MARK: - the request

    private func receiveRequest() {
        client.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { [weak self] data, _, isComplete, error in
            guard let self, !self.done else { return }
            if let data { self.buffer.append(data) }
            do {
                if self.head == nil { self.head = try HTTPHead.parse(self.buffer) }
                if let head = self.head {
                    if !self.sentContinue, head.header("Expect")?.lowercased() == "100-continue" {
                        self.sentContinue = true
                        self.client.send(content: Data("HTTP/1.1 100 Continue\r\n\r\n".utf8), completion: .idempotent)
                    }
                    if let body = try head.body(in: self.buffer) {
                        self.handle(head, body)
                        return
                    }
                }
            } catch let e as HTTPError {
                self.respondError(e.status, code: e.code, message: e.message)
                return
            } catch {
                self.close()
                return
            }
            if isComplete || error != nil { self.close() } else { self.receiveRequest() }
        }
    }

    private func handle(_ head: HTTPHead, _ body: Data) {
        guard let gateway else { return close() }
        guard Gateway.hostAllowed(head.header("Host")) else {
            return respondError(403, code: "forbidden_host",
                                message: "このMacの外の名前（\(head.header("Host") ?? "")）では使えません")
        }
        if let o = head.header("Origin") {
            guard Gateway.isLocalOrigin(o) else {
                return respondError(403, code: "forbidden_origin",
                                    message: "このMacで開いたページ（localhost）からしか使えません: \(o)")
            }
            origin = o
        }
        if head.method == "OPTIONS" { return respondPreflight(head) }
        if let key = gateway.apiKey, head.header("Authorization") != "Bearer \(key)" {
            return respondError(401, code: "invalid_api_key", message: "APIキーが違います")
        }
        let path = head.path
        switch head.method {
        case "GET" where path == "/v1/models" || path == "/models":
            Task {
                let models = await gateway.handlers.models()
                self.queue.async { self.respondModels(models, only: nil) }
            }
        case "GET" where path.hasPrefix("/v1/models/"):
            let id = String(path.dropFirst("/v1/models/".count))
            Task {
                let models = await gateway.handlers.models()
                self.queue.async { self.respondModels(models, only: id.removingPercentEncoding ?? id) }
            }
        case "GET" where path == "/health":
            respondJSON(200, ["status": "ok"])
        case "POST" where path.hasPrefix("/v1/"):
            let requested = Gateway.requestedModel(in: body)
            watchClient()
            Task {
                let route = await gateway.handlers.route(requested)
                self.queue.async { self.follow(route, head: head, body: body, requested: requested) }
            }
        default:
            respondError(404, code: "not_found", message: "\(head.method) \(path) はありません")
        }
    }

    /// Notice the client going away (a stopped generation) so the run stops working on it too.
    private func watchClient() {
        client.receive(minimumIncompleteLength: 1, maximumLength: 1 << 16) { [weak self] _, _, isComplete, error in
            guard let self, !self.done else { return }
            if isComplete || error != nil { self.close() } else { self.watchClient() }
        }
    }

    private func follow(_ route: GatewayRoute, head: HTTPHead, body: Data, requested: String?) {
        guard !done else { return }
        switch route {
        case .refuse(let status, let code, let message, let retryAfter):
            respondError(status, code: code, message: message, retryAfter: retryAfter)
        case .forward(let port, let model, let fields):
            var body = body
            if requested != model || !fields.isEmpty,
               let rewritten = Gateway.replacingModel(in: body, with: model, adding: fields) {
                body = rewritten
            }
            forward(head, body: body, port: port)
        }
    }

    // MARK: - passing a request to a run

    private func forward(_ head: HTTPHead, body: Data, port: Int) {
        guard let nwPort = NWEndpoint.Port(rawValue: UInt16(clamping: port)) else { return upstreamFailed() }
        let up = NWConnection(host: .ipv4(.loopback), port: nwPort, using: .tcp)
        upstream = up
        up.stateUpdateHandler = { [weak self] state in
            guard let self, !self.done else { return }
            switch state {
            case .ready:
                guard !self.upstreamConnected else { return }
                self.upstreamConnected = true
                up.send(content: Gateway.upstreamHead(head, port: port, bodyLength: body.count) + body,
                        completion: .contentProcessed { [weak self] error in
                            if error != nil { self?.upstreamFailed() }
                        })
                self.pumpUpstream()
            case .waiting, .failed:
                self.upstreamFailed()          // nothing listens on the port forward (a refused connect waits)
            default:
                break
            }
        }
        up.start(queue: queue)
    }

    private func upstreamFailed() {
        guard !done else { return }
        if responseStarted { return close() }
        upstream?.cancel()
        upstream = nil
        respondError(502, code: "upstream_unreachable",
                     message: "モデルのサーバにつながりません（SSHをつなぎ直している途中かもしれません）。少し待ってから送り直してください。",
                     retryAfter: 10)
    }

    /// Copy the run's answer to the client as it arrives.
    private func pumpUpstream() {
        guard let up = upstream, !done else { return }
        up.receive(minimumIncompleteLength: 1, maximumLength: 1 << 16) { [weak self] data, _, isComplete, error in
            guard let self, !self.done else { return }
            var out = Data()
            if let data, !data.isEmpty {
                if self.responseStarted {
                    out = data
                } else {
                    self.responseHead.append(data)
                    if let end = self.responseHead.range(of: Data("\r\n\r\n".utf8)) {
                        out = Gateway.rewriteResponseHead(Data(self.responseHead[..<end.upperBound]), origin: self.origin)
                            + Data(self.responseHead[end.upperBound...])
                        self.responseStarted = true
                        self.responseHead = Data()
                    } else if self.responseHead.count > Gateway.maxHeadBytes {
                        return self.close()
                    }
                }
            }
            let finished = isComplete || error != nil
            if out.isEmpty {
                if !finished { return self.pumpUpstream() }
                return self.responseStarted ? self.close() : self.upstreamFailed()
            }
            self.client.send(content: out, contentContext: finished ? .finalMessage : .defaultMessage, isComplete: finished,
                             completion: .contentProcessed { [weak self] sendError in
                                 guard let self else { return }
                                 if sendError != nil || finished { self.close() } else { self.pumpUpstream() }
                             })
        }
    }

    // MARK: - the gateway's own answers

    private func respond(_ status: Int, headers: [(String, String)] = [], body: Data) {
        guard !done else { return }
        var headers = headers
        if let origin { headers += Gateway.corsHeaders(origin) }
        client.send(content: Gateway.response(status: status, headers: headers, body: body), contentContext: .finalMessage,
                    isComplete: true, completion: .contentProcessed { [weak self] _ in self?.close() })
    }

    private func respondJSON(_ status: Int, _ object: Any, headers: [(String, String)] = []) {
        let body = (try? JSONSerialization.data(withJSONObject: object, options: [.withoutEscapingSlashes])) ?? Data()
        respond(status, headers: [("Content-Type", "application/json; charset=utf-8")] + headers, body: body)
    }

    private func respondError(_ status: Int, code: String, message: String, retryAfter: Int? = nil) {
        let type = status >= 500 ? "server_error" : "invalid_request_error"
        respondJSON(status, ["error": ["message": message, "type": type, "code": code, "param": NSNull()] as [String: Any]],
                    headers: retryAfter.map { [("Retry-After", String($0))] } ?? [])
    }

    private func respondModels(_ models: [GatewayModel], only id: String?) {
        func entry(_ m: GatewayModel) -> [String: Any] {
            ["id": m.id, "object": "model", "created": 0, "owned_by": "cloudllm", "name": m.name, "status": m.state]
        }
        if let id {
            guard let m = models.first(where: { $0.id == id }) else {
                return respondError(404, code: "model_not_found", message: "モデル \(id) はありません")
            }
            return respondJSON(200, entry(m))
        }
        respondJSON(200, ["object": "list", "data": models.map(entry)] as [String: Any])
    }

    private func respondPreflight(_ head: HTTPHead) {
        respond(204, headers: [("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
                               ("Access-Control-Allow-Headers",
                                head.header("Access-Control-Request-Headers") ?? "Authorization, Content-Type"),
                               ("Access-Control-Max-Age", "600")], body: Data())
    }
}
