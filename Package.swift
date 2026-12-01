// swift-tools-version: 6.4
import PackageDescription

let package = Package(
    name: "tensor",
    platforms: [
        .macOS(.v27),
        .iOS(.v27),
        .tvOS(.v27),
        .watchOS(.v27),
        .visionOS(.v27),
    ],
    products: [
        .library(
            name: "Tensor",
            targets: ["Tensor"]
        ),
        .library(
            name: "Tensor Standard Library Integration",
            targets: ["Tensor Standard Library Integration"]
        ),
        .library(
            name: "Tensor Apple Foundation Integration",
            targets: ["Tensor Apple Foundation Integration"]
        ),
        .library(name: "Tensors Operations", targets: ["Tensors Operations"]),
        .library(name: "Tensors", targets: ["Tensors"]),
        .library(name: "Tensors Test Support", targets: ["Tensors Test Support"]),
    ],
    dependencies: [
        .package(
            url: "https://github.com/rule-codes/index",
            branch: "main"
        ),
        .package(
            url: "https://github.com/rule-codes/cardinal",
            branch: "main"
        ),
        .package(
            url: "https://github.com/rule-codes/ordinal",
            branch: "main"
        ),
        .package(
            url: "https://github.com/rule-codes/difference",
            branch: "main"
        ),
        .package(
            url: "https://github.com/rule-codes/polarity",
            branch: "main"
        ),
        .package(
            url: "https://github.com/rule-codes/tagged",
            branch: "main"
        ),
        .package(
            url: "https://github.com/rule-codes/buffer",
            branch: "main"
        ),
        .package(
            url: "https://github.com/rule-codes/buffer-linear",
            branch: "main"
        ),
        .package(
            url: "https://github.com/rule-codes/storage",
            branch: "main",
            traits: ["Generational", "Memory"]
        ),
        .package(
            url: "https://github.com/rule-codes/memory",
            branch: "main"
        ),
        .package(
            url: "https://github.com/rule-codes/memory-allocation",
            branch: "main"
        ),
        .package(
            url: "https://github.com/rule-codes/complex",
            branch: "main"
        ),
        .package(
            url: "https://github.com/rule-codes/numeric",
            branch: "main"
        ),
        .package(
            url: "https://github.com/rule-codes/vector",
            branch: "main"
        ),
    ],
    targets: [

        .target(
            name: "Tensor",
            dependencies: [
                .product(name: "Index", package: "index"),
                .product(name: "Cardinal", package: "cardinal"),
                .product(name: "Ordinal", package: "ordinal"),
                .product(name: "Difference", package: "difference"),
                .product(name: "Polarity", package: "polarity"),
                .product(name: "Buffer", package: "buffer"),
                .product(
                    name: "Buffer Linear",
                    package: "buffer-linear"
                ),
                .product(
                    name: "Buffer Linear Primitive",
                    package: "buffer-linear"
                ),
                .product(name: "Tagged", package: "tagged"),
                .product(name: "Storage", package: "storage"),
                .product(name: "Memory", package: "memory"),
                .product(name: "Memory Allocator", package: "memory-allocation"),
                .product(
                    name: "Memory Allocator Protocol",
                    package: "memory-allocation"
                ),
            ]
        ),

        .target(
            name: "Tensor Standard Library Integration",
            dependencies: [
                .target(name: "Tensor")
            ]
        ),

        .target(
            name: "Tensor Apple Foundation Integration",
            dependencies: [
                .target(name: "Tensor"),
                .target(name: "Tensor Standard Library Integration"),
            ]
        ),

        .testTarget(
            name: "Tensor Tests",
            dependencies: [
                .target(name: "Tensor")
            ]
        ),
        .target(
            name: "Tensors Core",
            dependencies: [
                .target(name: "Tensor"),
                .product(name: "Complex", package: "complex"),
                .product(name: "Numeric", package: "numeric"),
                .product(name: "Vector", package: "vector"),
            ]
        ),
        .target(
            name: "Tensors Operations",
            dependencies: [
                .target(name: "Tensors Core"),
                .product(name: "Cardinal", package: "cardinal"),
                .product(name: "Ordinal", package: "ordinal"),
            ]
        ),
        .target(
            name: "Tensors",
            dependencies: [
                .target(name: "Tensors Core"),
                .target(name: "Tensors Operations"),
            ]
        ),
        .target(
            name: "Tensors Test Support",
            dependencies: [
                .target(name: "Tensors"),
                .target(name: "Tensor"),
            ],
            path: "Tests/Tensors Support"
        ),
        .testTarget(
            name: "Tensors Tests",
            dependencies: [
                .target(name: "Tensors"),
                .target(name: "Tensors Test Support"),
                .product(name: "Cardinal", package: "cardinal"),
                .product(name: "Ordinal", package: "ordinal"),
            ]
        ),
    ],
    swiftLanguageModes: [.v6]
)

for target in package.targets where ![.system, .binary, .plugin, .macro].contains(target.type) {
    target.swiftSettings =
        (target.swiftSettings ?? []) + [
            .strictMemorySafety(),
            .enableUpcomingFeature("ExistentialAny"),
            .enableUpcomingFeature("InternalImportsByDefault"),
            .enableUpcomingFeature("MemberImportVisibility"),
            .enableUpcomingFeature("NonisolatedNonsendingByDefault"),
            .enableUpcomingFeature("InferIsolatedConformances"),
            .enableExperimentalFeature("Lifetimes"),
            .treatAllWarnings(as: .error),
        ]
}
