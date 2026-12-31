public import Cardinal

extension Tensor.Broadcast {

    public enum Error: Swift::Error, Equatable {

        case elementCountOverflow

        case incompatibleShapes(axis: Cardinal, lhs: Cardinal, rhs: Cardinal)

        case rankMismatch(lhs: Cardinal, rhs: Cardinal)
    }
}

extension Tensor.Broadcast.Error: Swift.Hashable {}
