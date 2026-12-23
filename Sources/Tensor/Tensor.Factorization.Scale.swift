extension Tensor.Factorization {

    @usableFromInline
    struct Scale {

        @usableFromInline
        var exponents: [Element.Exponent]

        @inlinable
        init(exponents: [Element.Exponent]) {
            self.exponents = exponents
        }
    }
}

extension Tensor.Factorization.Scale {

    @inlinable
    init?(_ entries: [Element], order: Int) {
        var exponents = [Element.Exponent]()
        exponents.reserveCapacity(2 * order)
        for row in 0..<order {
            var largest: Element = 0
            for column in 0..<order { largest = Swift.max(largest, entries[row * order + column].magnitude) }
            guard largest > 0 else { return nil }
            exponents.append(largest.exponent)
        }
        for column in 0..<order {
            var largest: Element.Exponent?
            for row in 0..<order where entries[row * order + column] != 0 {
                let exponent = entries[row * order + column].exponent - exponents[row]
                largest = Swift.max(largest ?? exponent, exponent)
            }
            guard let largest else { return nil }
            exponents.append(largest)
        }
        self.init(exponents: exponents)
    }

    @inlinable
    func size(of entry: Element, row: Int, column: Int) -> Element {
        let order = exponents.count / 2
        return Element(sign: .plus, exponent: -exponents[row] - exponents[order + column], significand: entry.magnitude)
    }
}
