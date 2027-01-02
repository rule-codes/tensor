public import Buffer
public import Buffer_Linear
public import Cardinal
public import Memory
public import Storage
public import Tagged

extension Tensor {

    public struct `Value`<Element: ~Copyable, let Rank: Int, Layout: Tensor.Layout.`Protocol`>:
        ~Copyable
    {

        @usableFromInline
        package let _shape: Tensor.Shape<Rank>

        @usableFromInline
        package let _strides: Tensor.Strides<Rank>

        @usableFromInline
        package let _storage:
            Buffer<Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>>
                .Linear

        @inlinable
        init(
            shape: Tensor.Shape<Rank>,
            strides: Tensor.Strides<Rank>,
            storage:
                consuming Buffer<
                    Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>
                >.Linear
        ) {
            self._shape = shape
            self._strides = strides
            self._storage = storage
        }
    }
}

extension Tensor.Value where Element: ~Copyable {

    @inlinable
    init(
        rowMajor shape: Tensor.Shape<Rank>,
        storage:
            consuming Buffer<
                Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>
            >.Linear
    ) {
        self.init(shape: shape, strides: Tensor.Strides(rowMajor: shape), storage: storage)
    }

    @inlinable
    package init(
        columnMajor shape: Tensor.Shape<Rank>,
        storage:
            consuming Buffer<
                Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>
            >.Linear
    ) {
        self.init(shape: shape, strides: Tensor.Strides(columnMajor: shape), storage: storage)
    }
}

extension Tensor.Value where Element: ~Copyable {

    @inlinable
    public var shape: Tensor.Shape<Rank> {
        _shape
    }

    @inlinable
    public var strides: Tensor.Strides<Rank> {
        _strides
    }

    @inlinable
    static func storage(
        for shape: Tensor.Shape<Rank>
    ) -> Buffer<Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>>.Linear {
        Buffer<Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>>.Linear(
            minimumCapacity: .init(clamping: Tagged<Element, Cardinal>(_unchecked: shape.count))
        )
    }

    @inlinable
    static func append(
        _ element: consuming Element,
        to storage: inout Buffer<Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>>.Linear
    ) {
        storage.append(element)
    }

    @inlinable
    func forEach(_ body: (borrowing Element) -> Void) {
        _storage.forEach(body)
    }
}

extension Tensor.`Value`: Swift.Sendable
where Element: ~Copyable & Swift.Sendable, Layout: Swift.Sendable {}
