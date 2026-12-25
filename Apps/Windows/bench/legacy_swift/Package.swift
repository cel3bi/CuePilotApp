// swift-tools-version: 6.0
// Builds the ORIGINAL CuePilot vision code (repo-root Sources/) on Windows so
// it can be benchmarked as-is. Nothing under Sources/ is copied into git:
// build.ps1 links _src/<Module> -> ../../../../Sources/<Module> (directory
// junctions, gitignored) before invoking SwiftPM, because SwiftPM refuses
// target paths outside the package root.

import PackageDescription

let package = Package(
    name: "LegacySwiftBench",
    targets: [
        .target(name: "CueGeometry", path: "_src/CueGeometry"),
        .target(name: "CueDiagnostics", path: "_src/CueDiagnostics"),
        .target(
            name: "CueVision",
            dependencies: ["CueGeometry", "CueDiagnostics"],
            path: "_src/CueVision"
        ),
        .executableTarget(
            name: "legacy-detect",
            dependencies: ["CueVision", "CueGeometry"],
            path: "Sources/legacy-detect"
        ),
    ]
)
