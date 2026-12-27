extension Tensor.Factorization {

    @usableFromInline
    struct Triangles: Swift.Hashable {

        @usableFromInline
        var elements: [Element]

        @usableFromInline
        let order: Int

        @inlinable
        init(elements: [Element], order: Int) {
            self.elements = elements
            self.order = order
        }
    }
}

extension Tensor.Factorization.Triangles: Swift.Sendable where Element: Swift.Sendable {}

extension Tensor.Factorization.Triangles {

    @inlinable
    var indices: Range<Int> { 0..<order }

    @inlinable
    func indices(after index: Int) -> Range<Int> { (index &+ 1)..<order }

    @inlinable
    func offset(_ row: Int, _ column: Int) -> Int { row &* order &+ column }

    @inlinable
    subscript(row: Int, column: Int) -> Element { elements[offset(row, column)] }

    @inlinable
    mutating func exchange(_ row: Int, _ other: Int) {
        for column in indices {
            elements.swapAt(offset(row, column), offset(other, column))
        }
    }

    @inlinable
    mutating func eliminate(_ column: Int, from row: Int) {
        let factor = self[row, column] / self[column, column]
        replace(row, column, with: factor)
        for index in indices(after: column) {
            replace(row, index, with: self[row, index] - factor * self[column, index])
        }
    }

    @inlinable
    mutating func replace(_ row: Int, _ column: Int, with element: Element) {
        elements[offset(row, column)] = element
    }
}
