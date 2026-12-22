public import Buffer
public import Buffer_Linear
public import Memory
public import Storage

extension Tensor.Dynamic {

    public struct `Value`<Element: ~Copyable>: ~Copyable {

        @usableFromInline
        package var _shape: Tensor.Dynamic.Shape

        @usableFromInline
        package var _storage:
            Buffer<Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>>
                .Linear

        @inlinable
        public init(
            shape: Tensor.Dynamic.Shape,
            storage:
                consuming Buffer<
                    Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>
                >.Linear
        ) {
            self._shape = shape
            self._storage = storage
        }
    }
}

extension Tensor.Dynamic.`Value`: Swift.Sendable where Element: Swift.Sendable {}
