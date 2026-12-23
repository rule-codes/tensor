public import Buffer
public import Buffer_Linear
public import Cardinal
public import Difference
public import Index
public import Memory
public import Ordinal
public import Polarity
public import Storage
public import Tagged

extension Tensor.Value where Element: Copyable {

    @inlinable
    func step(along axis: Int) -> Int {
        do throws(Difference.Error) {
            return try Int(_strides.values[axis])
        } catch {
            preconditionFailure("Strides of a constructed tensor are representable as Int: \(error)")
        }
    }

    @inlinable
    func entry(_ index: Int) -> Element where Rank == 1 {
        _storage[Index<Element>(_unchecked: Ordinal(UInt(index * step(along: 0))))]
    }

    @inlinable
    func entry(_ row: Int, _ column: Int) -> Element where Rank == 2 {
        _storage[Index<Element>(_unchecked: Ordinal(UInt(row * step(along: 0) + column * step(along: 1))))]
    }

    @inlinable
    public func map<NewElement: Copyable, E: Swift::Error>(
        _ transform: (Element) throws(E) -> NewElement
    ) throws(E) -> Tensor.Value<NewElement, Rank, Tensor.Layout.Row> {
        let count = self._shape.count
        var storage = Buffer<
            Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<NewElement>
        >.Linear(
            minimumCapacity: Tagged<NewElement, Cardinal>(_unchecked: count)
        )

        let n: Int
        do throws(Cardinal.Error) {
            n = try Int(count)
        } catch {
            preconditionFailure("Tensor extent exceeds Int.max")
        }
        for i in 0..<n {
            let position = Tensor.Broadcast.position(ofLinearIndex: Ordinal(UInt(i)), in: self._shape)
            let offset = position.linearize(strides: self._strides)
            precondition(offset.polarity != .negative, "Tensor linear offset must be nonnegative")
            let idx = Index<Element>(_unchecked: Ordinal(offset.magnitude.value))
            storage.append(try transform(self._storage[idx]))
        }
        return Tensor.Value<NewElement, Rank, Tensor.Layout.Row>(
            shape: self._shape,
            strides: Tensor.Strides<Rank>(rowMajor: self._shape),
            storage: storage
        )
    }

    @inlinable
    public func reshape<let NewRank: Int>(
        to newShape: Tensor.Shape<NewRank>
    ) throws(Tensor.Reshape.Error) -> Tensor.Value<Element, NewRank, Tensor.Layout.Row> {
        let fromCount = self._shape.count
        let toCount = newShape.count
        if fromCount != toCount {
            throw .productNotPreserved(from: fromCount, to: toCount)
        }
        var storage = Buffer<
            Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>
        >.Linear(
            minimumCapacity: Tagged<Element, Cardinal>(_unchecked: toCount)
        )

        let n: Int
        do throws(Cardinal.Error) {
            n = try Int(toCount)
        } catch {
            preconditionFailure("Tensor extent exceeds Int.max")
        }
        for i in 0..<n {
            let position = Tensor.Broadcast.position(ofLinearIndex: Ordinal(UInt(i)), in: self._shape)
            let offset = position.linearize(strides: self._strides)
            precondition(offset.polarity != .negative, "Tensor linear offset must be nonnegative")
            let idx = Index<Element>(_unchecked: Ordinal(offset.magnitude.value))
            storage.append(self._storage[idx])
        }
        return Tensor.Value<Element, NewRank, Tensor.Layout.Row>(
            shape: newShape,
            strides: Tensor.Strides<NewRank>(rowMajor: newShape),
            storage: storage
        )
    }

    @inlinable
    public func element(
        at position: Tensor.Index.Position<Rank>
    ) throws(Tensor.Index.Error) -> Element {
        try position.validate(against: _shape)
        let offset = position.linearize(strides: _strides)

        precondition(offset.polarity != .negative, "Tensor linear offset must be nonnegative")
        let flatIndex = Index<Element>(_unchecked: Ordinal(offset.magnitude.value))
        return _storage[flatIndex]
    }

    @inlinable
    public func transposed() -> Tensor.Value<Element, Rank, Tensor.Layout.Strided>
    where Rank == 2 {
        var newDims = InlineArray<2, Cardinal>(repeating: .zero)
        newDims[0] = _shape.dims[1]
        newDims[1] = _shape.dims[0]
        let newShape = Tensor.Shape<2>(newDims)
        let count = newShape.count
        var newStorage = Buffer<
            Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>
        >.Linear(
            minimumCapacity: Tagged<Element, Cardinal>(_unchecked: count)
        )

        let rows: Int
        do throws(Cardinal.Error) {
            rows = try Int(newDims[0])
        } catch {
            preconditionFailure("Tensor extent exceeds Int.max")
        }
        let cols: Int
        do throws(Cardinal.Error) {
            cols = try Int(newDims[1])
        } catch {
            preconditionFailure("Tensor extent exceeds Int.max")
        }
        let stride0: Int
        do throws(Difference.Error) {
            stride0 = try Int(_strides.values[0])
        } catch {
            preconditionFailure("Strides of a constructed tensor are representable as Int: \(error)")
        }
        let stride1: Int
        do throws(Difference.Error) {
            stride1 = try Int(_strides.values[1])
        } catch {
            preconditionFailure("Strides of a constructed tensor are representable as Int: \(error)")
        }
        for newI in 0..<rows {
            for newJ in 0..<cols {

                let srcOffset = newJ * stride0 + newI * stride1
                precondition(srcOffset >= 0)
                let idx = Index<Element>(_unchecked: Ordinal(UInt(srcOffset)))
                newStorage.append(_storage[idx])
            }
        }
        let newStrides = Tensor.Strides<2>(rowMajor: newShape)
        return Tensor.Value<Element, 2, Tensor.Layout.Strided>(
            shape: newShape,
            strides: newStrides,
            storage: newStorage
        )
    }
}
