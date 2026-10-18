// swift-tools-version: 6.0
import PackageDescription

let v5: [SwiftSetting] = [.swiftLanguageMode(.v5)]

let package = Package(
    name: "CloudLLM",
    platforms: [.macOS(.v14)],
    products: [
        // not "CloudLLM": it would collide with "cloudllm" on a case-insensitive disk
        .executable(name: "CloudLLMApp", targets: ["CloudLLMApp"]),
        .executable(name: "cloudllm", targets: ["cloudllm"]),
    ],
    targets: [
        .target(name: "CloudLLMCore", swiftSettings: v5),
        .executableTarget(name: "CloudLLMApp", dependencies: ["CloudLLMCore"], swiftSettings: v5),
        .executableTarget(name: "cloudllm", dependencies: ["CloudLLMCore"], swiftSettings: v5),
        .testTarget(name: "CloudLLMCoreTests", dependencies: ["CloudLLMCore"], swiftSettings: v5),
    ]
)
