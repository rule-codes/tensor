public import Cardinal

extension Tensor.Shape {

    @usableFromInline
    struct Walk {

        @usableFromInline
        let shape: Tensor.Shape<Rank>

        @usableFromInline
        let steps: InlineArray<Rank, Int>

        @usableFromInline
        var position: InlineArray<Rank, Int>

        @usableFromInline
        var offset: Int

        @usableFromInline
        var remaining: Int

        @inlinable
        init(_ shape: Tensor.Shape<Rank>, strides: Tensor.Strides<Rank>) {
            self.shape = shape
            self.steps = strides.steps
            self.position = InlineArray(repeating: 0)
            self.offset = 0
            self.remaining = Int(bitPattern: shape.count)
        }
    }
}

extension Tensor.Shape.Walk: Swift.Sequence, Swift.IteratorProtocol {

    @inlinable
    mutating func next() -> Int? {
        guard remaining != 0 else { return nil }
        remaining &-= 1
        let current = offset
        for axis in position.indices.reversed() {
            let following = position[axis] &+ 1
            guard following == Int(bitPattern: shape.dims[axis]) else {
                position[axis] = following
                offset &+= steps[axis]
                break
            }
            offset &-= position[axis] &* steps[axis]
            position[axis] = 0
        }
        return current
    }
}
