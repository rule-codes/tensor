extension Tensor.Factorization {

    @usableFromInline
    struct Scale {

        @usableFromInline
        var exponents: [Int]

        @inlinable
        init(exponents: [Int]) {
            self.exponents = exponents
        }
    }
}

extension Tensor.Factorization.Scale {

    @inlinable
    init?(_ matrix: Tensor.Factorization<Element>.Triangles) {
        var exponents = [Int]()
        exponents.reserveCapacity(2 &* matrix.order)
        for row in matrix.indices {
            var largest: Element = 0
            for column in matrix.indices { largest = Swift.max(largest, matrix[row, column].magnitude) }
            guard largest > 0 else { return nil }
            exponents.append(Int(clamping: largest.exponent))
        }
        for column in matrix.indices {
            var largest: Int?
            for row in matrix.indices where matrix[row, column] != 0 {
                let exponent = Int(clamping: matrix[row, column].exponent) &- exponents[row]
                largest = Swift.max(largest ?? exponent, exponent)
            }
            guard let largest else { return nil }
            exponents.append(largest)
        }
        self.init(exponents: exponents)
    }

    @inlinable
    func size(of entry: Element, row: Int, column: Int, order: Int) -> Element {
        let exponent = 0 &- exponents[row] &- exponents[order &+ column]
        return Element(sign: .plus, exponent: Element.Exponent(clamping: exponent), significand: entry.magnitude)
    }
}
