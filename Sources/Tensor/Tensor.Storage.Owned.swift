extension Tensor.Storage {

    public struct Owned: Sendable {

        @inlinable
        public init() {}
    }
}

extension Tensor.Storage.Owned: Swift.Equatable {}
extension Tensor.Storage.Owned: Swift.Hashable {}
