public import Cardinal

extension Tensor.Reshape {

    public enum Error: Swift::Error, Equatable {

        case productNotPreserved(from: Cardinal, to: Cardinal)

        case notContiguous
    }
}

extension Tensor.Reshape.Error: Swift.Hashable {}
