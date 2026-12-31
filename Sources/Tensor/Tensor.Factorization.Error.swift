public import Cardinal

extension Tensor.Factorization {

    public enum Error: Swift::Error, Equatable {

        case notSquare(rows: Cardinal, columns: Cardinal)

        case notFinite

        case singular
    }
}

extension Tensor.Factorization.Error: Swift.Hashable {}
