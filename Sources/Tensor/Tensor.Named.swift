public import Buffer
public import Buffer_Linear
public import Cardinal
public import Memory
public import Storage

extension Tensor {

    public struct Named<Element: ~Copyable, each Axis: Tensor.Axis.`Protocol`>: ~Copyable {

        @usableFromInline
        package var _dims: [Cardinal]

        @usableFromInline
        package var _storage:
            Buffer<Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>>
                .Linear

        @inlinable
        public init(
            storage:
                consuming Buffer<
                    Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Element>
                >.Linear
        ) {
            var rank = 0
            repeat (each Axis).count(into: &rank)
            var dims: [Cardinal] = []
            dims.reserveCapacity(rank)
            repeat dims.append((each Axis).size)
            self._dims = dims
            self._storage = storage
        }
    }
}
