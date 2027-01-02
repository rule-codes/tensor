public import Cardinal

extension Tensor.Shape {

    public enum Error: Swift::Error, Equatable {

        case elementCountMismatch(expected: Cardinal, actual: Cardinal)

        case elementCountOverflow

        case unexpectedScalarShape

        case zeroDimensionForbidden(axis: Cardinal)
    }
}

extension Tensor.Shape.Error: Swift.Hashable {}
