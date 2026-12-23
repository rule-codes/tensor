public import Cardinal

extension Tensor.Factorization {

    public enum Error: Swift::Error, Sendable, Equatable {

        case notSquare(rows: Cardinal, columns: Cardinal)

        case notFinite

        case singular
    }
}

extension Tensor.Factorization.Error: Swift.Hashable {}
