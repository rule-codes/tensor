extension Tensor.Storage {

    public struct Aligned: Sendable {

        @inlinable
        public init() {}
    }
}

extension Tensor.Storage.Aligned: Swift.Equatable {}
extension Tensor.Storage.Aligned: Swift.Hashable {}
