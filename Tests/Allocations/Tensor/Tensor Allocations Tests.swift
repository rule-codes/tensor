#if (os(macOS) || os(Linux)) && !DEBUG
    import Benchmark
    import Buffer
    import Buffer_Linear
    import Cardinal
    import Difference
    import Memory
    import Ordinal
    import Storage
    import Tagged
    import Tensor
    import Testing

    enum Width: Tensor.Axis.`Protocol` {
        static var size: Cardinal { 2 }
    }

    extension Allocations {
        static func shape<let Rank: Int>(_ dims: InlineArray<Rank, Cardinal>) -> Tensor.Shape<Rank> {
            do throws(Tensor.Shape<Rank>.Error) {
                return try Tensor.Shape<Rank>(dims)
            } catch {
                preconditionFailure("\(error)")
            }
        }

        static func value<let Rank: Int>(
            _ shape: Tensor.Shape<Rank>,
            _ elements: [Double]
        ) -> Tensor.Value<Double, Rank, Tensor.Layout.Row> {
            do throws(Tensor.Shape<Rank>.Error) {
                return try Tensor.Value(shape: shape, elements: elements)
            } catch {
                preconditionFailure("\(error)")
            }
        }

        static let vectorShape: Tensor.Shape<1> = Self.shape([3])
        static let matrixShape: Tensor.Shape<2> = Self.shape([2, 2])
        static let batchShape: Tensor.Shape<3> = Self.shape([1, 2, 2])
        static let flatShape: Tensor.Shape<1> = Self.shape([4])
        static let matrixStrides: Tensor.Strides<2> = Tensor.Strides<2>(rowMajor: Self.matrixShape)
        static let corner: Tensor.Index.Position<2> = Tensor.Index.Position<2>([1, 1])
        static var vector: Tensor.Value<Double, 1, Tensor.Layout.Row> { Self.value(Self.vectorShape, [1, 2, 3]) }
        static var pair: Tensor.Value<Double, 1, Tensor.Layout.Row> { Self.value(Self.shape([2]), [1, 2]) }
        static var matrix: Tensor.Value<Double, 2, Tensor.Layout.Row> { Self.value(Self.matrixShape, [1, 2, 3, 4]) }
        static var batch: Tensor.Value<Double, 3, Tensor.Layout.Row> { Self.value(Self.batchShape, [1, 2, 3, 4]) }

        static let factorization: Tensor.Factorization<Double> = {
            do throws(Tensor.Factorization<Double>.Error) {
                return try Self.matrix.factorization()
            } catch {
                preconditionFailure("\(error)")
            }
        }()

        @Test
        func `Tensor.Shape.init(_:) makes no allocation`() {
            Self.record("Tensor.Shape.init(_:)", expected: 0) {
                do throws(Tensor.Shape<2>.Error) {
                    Benchmark.consume(try Tensor.Shape<2>([2, 2]))
                } catch {}
            }
        }

        @Test
        func `Tensor.Shape.count makes no allocation`() {
            Self.record("Tensor.Shape.count", expected: 0) { Benchmark.consume(Self.batchShape.count) }
        }

        @Test
        func `Tensor.Strides.init(_:) makes no allocation`() {
            Self.record("Tensor.Strides.init(_:)", expected: 0) {
                Benchmark.consume(Tensor.Strides<2>([.zero, .zero]))
            }
        }

        @Test
        func `Tensor.Strides.init(rowMajor:) makes no allocation`() {
            Self.record("Tensor.Strides.init(rowMajor:)", expected: 0) {
                Benchmark.consume(Tensor.Strides<3>(rowMajor: Self.batchShape))
            }
        }

        @Test
        func `Tensor.Strides.init(columnMajor:) makes no allocation`() {
            Self.record("Tensor.Strides.init(columnMajor:)", expected: 0) {
                Benchmark.consume(Tensor.Strides<3>(columnMajor: Self.batchShape))
            }
        }

        @Test
        func `Tensor.Index.Position.init(_:) makes no allocation`() {
            Self.record("Tensor.Index.Position.init(_:)", expected: 0) {
                Benchmark.consume(Tensor.Index.Position<2>([0, 1]))
            }
        }

        @Test
        func `Tensor.Index.Position.linearize(strides:) makes no allocation`() {
            Self.record("Tensor.Index.Position.linearize(strides:)", expected: 0) {
                do throws(Difference.Error) {
                    Benchmark.consume(try Self.corner.linearize(strides: Self.matrixStrides))
                } catch {}
            }
        }

        @Test
        func `Tensor.Index.Position.validate(against:) makes no allocation`() {
            Self.record("Tensor.Index.Position.validate(against:)", expected: 0) {
                do throws(Tensor.Index.Error) {
                    Benchmark.consume(try Self.corner.validate(against: Self.matrixShape))
                } catch {}
            }
        }

        @Test
        func `Tensor.Slice.Specification.init(_:) makes no allocation`() {
            Self.record("Tensor.Slice.Specification.init(_:)", expected: 0) {
                Benchmark.consume(Tensor.Slice.Specification<2>([.full, .single(0)]))
            }
        }

        @Test
        func `Tensor.Broadcast.align(_:_:) makes no allocation`() {
            Self.record("Tensor.Broadcast.align(_:_:)", expected: 0) {
                do throws(Tensor.Broadcast.Error) {
                    Benchmark.consume(try Tensor.Broadcast.align(Self.matrixShape, Self.shape([1, 2])))
                } catch {}
            }
        }

        @Test
        func `Tensor.Broadcast.position(ofLinearIndex:in:) makes no allocation`() {
            Self.record("Tensor.Broadcast.position(ofLinearIndex:in:)", expected: 0) {
                Benchmark.consume(Tensor.Broadcast.position(ofLinearIndex: 3, in: Self.batchShape))
            }
        }

        @Test
        func `Tensor.Broadcast.strides(of:aligned:) makes no allocation`() {
            Self.record("Tensor.Broadcast.strides(of:aligned:)", expected: 0) {
                Benchmark.consume(Tensor.Broadcast.strides(of: Self.shape([1, 2]), aligned: Self.matrixShape))
            }
        }

        @Test
        func `Tensor.Dynamic.Shape.init(_:) makes no allocation`() {
            Self.record("Tensor.Dynamic.Shape.init(_:)", expected: 0) {
                Benchmark.consume(Tensor.Dynamic.Shape([2, 2]))
            }
        }

        @Test
        func `Tensor.Dynamic.Value.init(shape:storage:) makes one allocation`() {
            Self.record("Tensor.Dynamic.`Value`.init(shape:storage:)", expected: 1) {
                let value = Tensor.Dynamic.Value<Double>(
                    shape: Tensor.Dynamic.Shape([]),
                    storage: Buffer<Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Double>>.Linear(minimumCapacity: .init(clamping: Tagged<Double, Cardinal>(_unchecked: 1)))
                )
                _ = consume value
            }
        }

        @Test
        func `Tensor.Named.init(storage:) makes two allocations`() {
            Self.record("Tensor.Named.init(storage:)", expected: 2) {
                let value = Tensor.Named<Double, Width, Width>(
                    storage: Buffer<Storage::Storage<Memory.Allocator<Memory.Heap>>.Contiguous<Double>>.Linear(minimumCapacity: .init(clamping: Tagged<Double, Cardinal>(_unchecked: 4)))
                )
                _ = consume value
            }
        }

        @Test
        func `Tensor.Value.init(shape:elements:) makes one allocation`() {
            Self.record("Tensor.Value.init(shape:elements:)", expected: 1) {
                do throws(Tensor.Shape<2>.Error) {
                    let value = try Tensor.Value<Double, 2, Tensor.Layout.Row>(shape: Self.matrixShape, elements: [1, 2, 3, 4])
                    _ = consume value
                } catch {}
            }
        }

        @Test
        func `Tensor.Value.shape makes no allocation`() {
            let matrix = Self.matrix
            Self.record("Tensor.Value.shape", expected: 0) { Benchmark.consume(matrix.shape) }
        }

        @Test
        func `Tensor.Value.strides makes no allocation`() {
            let matrix = Self.matrix
            Self.record("Tensor.Value.strides", expected: 0) { Benchmark.consume(matrix.strides) }
        }

        @Test
        func `Tensor.Value.element(at:) makes no allocation`() {
            let matrix = Self.matrix
            Self.record("Tensor.Value.element(at:)", expected: 0) {
                do throws(Tensor.Index.Error) {
                    Benchmark.consume(try matrix.element(at: Self.corner))
                } catch {}
            }
        }

        @Test
        func `Tensor.Value.map(_:) makes one allocation`() {
            let matrix = Self.matrix
            Self.record("Tensor.Value.map(_:)", expected: 1) {
                let value = matrix.map { $0 + 1 }
                _ = consume value
            }
        }

        @Test
        func `Tensor.Value.reshape(to:) makes one allocation`() {
            let matrix = Self.matrix
            Self.record("Tensor.Value.reshape(to:)", expected: 1) {
                do throws(Tensor.Reshape.Error) {
                    let value = try matrix.reshape(to: Self.flatShape)
                    _ = consume value
                } catch {}
            }
        }

        @Test
        func `Tensor.Value.transposed() makes one allocation`() {
            let matrix = Self.matrix
            Self.record("Tensor.Value.transposed()", expected: 1) {
                let value = matrix.transposed()
                _ = consume value
            }
        }

        @Test
        func `Tensor.Value.adding(_:) makes one allocation`() {
            let matrix = Self.matrix
            Self.record("Tensor.Value.adding(_:)", expected: 1) {
                do throws(Tensor.Broadcast.Error) {
                    let value = try matrix.adding(matrix)
                    _ = consume value
                } catch {}
            }
        }

        @Test
        func `Tensor.Value.subtracting(_:) makes one allocation`() {
            let matrix = Self.matrix
            Self.record("Tensor.Value.subtracting(_:)", expected: 1) {
                do throws(Tensor.Broadcast.Error) {
                    let value = try matrix.subtracting(matrix)
                    _ = consume value
                } catch {}
            }
        }

        @Test
        func `Tensor.Value.multiplying(elementWise:) makes one allocation`() {
            let matrix = Self.matrix
            Self.record("Tensor.Value.multiplying(elementWise:)", expected: 1) {
                do throws(Tensor.Broadcast.Error) {
                    let value = try matrix.multiplying(elementWise: matrix)
                    _ = consume value
                } catch {}
            }
        }

        @Test
        func `Tensor.Value.scaled(by:) makes one allocation`() {
            let matrix = Self.matrix
            Self.record("Tensor.Value.scaled(by:)", expected: 1) {
                let value = matrix.scaled(by: 2)
                _ = consume value
            }
        }

        @Test
        func `Tensor.Value.multiplied(by:) of a matrix makes one allocation`() {
            let matrix = Self.matrix
            Self.record("Tensor.Value.multiplied(by: Tensor.Value<Element, 2, Layout>)", expected: 1) {
                do throws(Tensor.Broadcast.Error) {
                    let value = try matrix.multiplied(by: matrix)
                    _ = consume value
                } catch {}
            }
        }

        @Test
        func `Tensor.Value.multiplied(by:) of a vector makes one allocation`() {
            let pair = Self.pair
            let matrix = Self.matrix
            Self.record("Tensor.Value.multiplied(by: Tensor.Value<Element, 1, Layout>)", expected: 1) {
                do throws(Tensor.Broadcast.Error) {
                    let value = try matrix.multiplied(by: pair)
                    _ = consume value
                } catch {}
            }
        }

        @Test
        func `Tensor.Value.multiplied(batchedBy:) makes one allocation`() {
            let batch = Self.batch
            Self.record("Tensor.Value.multiplied(batchedBy:)", expected: 1) {
                do throws(Tensor.Broadcast.Error) {
                    let value = try batch.multiplied(batchedBy: batch)
                    _ = consume value
                } catch {}
            }
        }

        @Test
        func `Tensor.Value.sum() makes no allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.sum()", expected: 0) { Benchmark.consume(vector.sum()) }
        }

        @Test
        func `Tensor.Value.product() makes no allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.product()", expected: 0) { Benchmark.consume(vector.product()) }
        }

        @Test
        func `Tensor.Value.minimum() makes no allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.minimum()", expected: 0) { Benchmark.consume(vector.minimum()) }
        }

        @Test
        func `Tensor.Value.maximum() makes no allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.maximum()", expected: 0) { Benchmark.consume(vector.maximum()) }
        }

        @Test
        func `Tensor.Value.mean() makes no allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.mean()", expected: 0) { Benchmark.consume(vector.mean()) }
        }

        @Test
        func `Tensor.Value.variance() makes no allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.variance()", expected: 0) { Benchmark.consume(vector.variance()) }
        }

        @Test
        func `Tensor.Value.stdev() makes no allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.stdev()", expected: 0) { Benchmark.consume(vector.stdev()) }
        }

        @Test
        func `Tensor.Value.norm(p:) makes no allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.norm(p:)", expected: 0) { Benchmark.consume(vector.norm(p: 2)) }
        }

        @Test
        func `Tensor.Value.cos() makes one allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.cos()", expected: 1) {
                let value = vector.cos()
                _ = consume value
            }
        }

        @Test
        func `Tensor.Value.cosh() makes one allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.cosh()", expected: 1) {
                let value = vector.cosh()
                _ = consume value
            }
        }

        @Test
        func `Tensor.Value.exp() makes one allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.exp()", expected: 1) {
                let value = vector.exp()
                _ = consume value
            }
        }

        @Test
        func `Tensor.Value.log() makes one allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.log()", expected: 1) {
                let value = vector.log()
                _ = consume value
            }
        }

        @Test
        func `Tensor.Value.sin() makes one allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.sin()", expected: 1) {
                let value = vector.sin()
                _ = consume value
            }
        }

        @Test
        func `Tensor.Value.sinh() makes one allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.sinh()", expected: 1) {
                let value = vector.sinh()
                _ = consume value
            }
        }

        @Test
        func `Tensor.Value.sqrt() makes one allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.sqrt()", expected: 1) {
                let value = vector.sqrt()
                _ = consume value
            }
        }

        @Test
        func `Tensor.Value.tan() makes one allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.tan()", expected: 1) {
                let value = vector.tan()
                _ = consume value
            }
        }

        @Test
        func `Tensor.Value.tanh() makes one allocation`() {
            let vector = Self.vector
            Self.record("Tensor.Value.tanh()", expected: 1) {
                let value = vector.tanh()
                _ = consume value
            }
        }

        @Test
        func `Tensor.Factorization.order makes no allocation`() {
            Self.record("Tensor.Factorization.order", expected: 0) {
                Benchmark.consume(Self.factorization.order)
            }
        }

        @Test
        func `Tensor.Factorization.determinant makes no allocation`() {
            Self.record("Tensor.Factorization.determinant", expected: 0) {
                Benchmark.consume(Self.factorization.determinant)
            }
        }

        @Test
        func `Tensor.Value.factorization() makes three allocations`() {
            // CEILING: The value keeps two arrays, the triangles and the row order, and choosing pivots needs the exponents
            //   of the rows and columns in a third.
            let matrix = Self.matrix
            Self.record("Tensor.Value.factorization()", expected: 3) {
                do throws(Tensor.Factorization<Double>.Error) {
                    Benchmark.consume(try matrix.factorization())
                } catch {}
            }
        }

        @Test
        func `Tensor.Factorization.inverted() makes one allocation`() {
            Self.record("Tensor.Factorization.inverted()", expected: 1) {
                let value = Self.factorization.inverted()
                _ = consume value
            }
        }

        @Test
        func `Tensor.Factorization.solved(_: Tensor.Value<Element, 1, Layout>) makes one allocation`() {
            let pair = Self.pair
            Self.record("Tensor.Factorization.solved(_: Tensor.Value<Element, 1, Layout>)", expected: 1) {
                do throws(Tensor.Broadcast.Error) {
                    let value = try Self.factorization.solved(pair)
                    _ = consume value
                } catch {}
            }
        }

        @Test
        func `Tensor.Factorization.solved(_: Tensor.Value<Element, 2, Layout>) makes one allocation`() {
            let matrix = Self.matrix
            Self.record("Tensor.Factorization.solved(_: Tensor.Value<Element, 2, Layout>)", expected: 1) {
                do throws(Tensor.Broadcast.Error) {
                    let value = try Self.factorization.solved(matrix)
                    _ = consume value
                } catch {}
            }
        }
    }
#endif
