use alloc::vec::Vec;
use core::{marker::PhantomData, mem::MaybeUninit};

use crate::aabb::{Aabb, Bounded, IntersectsAabb};
use crate::bounding_hierarchy::{BHShape, BHValue};
use crate::bvh::bucket::{NUM_BUCKETS, with_buckets};
use crate::point_query::PointDistance;
use crate::utils::{Bucket, joint_aabb_of_shapes};

/// The [`BvhNode`] enum that describes a node in a [`Bvh`].
/// It's either a leaf node and references a shape (by holding its index)
/// or a regular node that has two child nodes.
/// The non-leaf node stores the [`Aabb`]s of its children.
///
/// [`Aabb`]: crate::aabb::Aabb
/// [`Bvh`]: crate::bvh::Bvh
/// [`BvhNode`]: crate::bvh::BvhNode
///
#[derive(Debug, Copy, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BvhNode<T: BHValue, const D: usize> {
    /// Leaf node.
    Leaf {
        /// The node's parent.
        parent_index: usize,

        /// The shape contained in this leaf.
        shape_index: usize,
    },
    /// Inner node.
    Node {
        /// The node's parent.
        parent_index: usize,

        /// Index of the left subtree's root node.
        child_l_index: usize,

        /// The convex hull of the shapes' [`Aabb`]'s in child_l.
        child_l_aabb: Aabb<T, D>,

        /// Index of the right subtree's root node.
        child_r_index: usize,

        /// The convex hull of the shapes' [`Aabb`]'s in child_r.
        child_r_aabb: Aabb<T, D>,
    },
}

impl<T: BHValue, const D: usize> BvhNode<T, D> {
    /// Builds a [`BvhNode`] recursively using SAH partitioning.
    ///
    /// [`BvhNode`]: crate::bvh::BvhNode
    ///
    pub fn build<S: BHShape<T, D>>(args: BvhNodeBuildArgs<S, T, D>) {
        if let Some((left, right)) = Self::prep_build(args) {
            Self::build(left);
            Self::build(right);
        }
    }

    /// Builds a [`BvhNode`] with a custom executor function using SAH partitioning.
    ///
    /// [`BvhNode`]: crate::bvh::BvhNode
    ///
    pub fn build_with_executor<S: BHShape<T, D>>(
        args: BvhNodeBuildArgs<S, T, D>,
        mut executor: impl FnMut(BvhNodeBuildArgs<S, T, D>, BvhNodeBuildArgs<S, T, D>),
    ) {
        if let Some((left, right)) = Self::prep_build(args) {
            executor(left, right);
        }
    }

    /// Builds a single [`BvhNode`] in the [`Bvh`] heirarchy.
    /// Returns the arguments needed to call this function and build the future
    /// children of this node. If you do not call this function using the arguments
    /// returned then the Bvh will not be completely built.
    ///
    /// [`BvhNode`]: crate::bvh::BvhNode
    ///
    fn prep_build<S: BHShape<T, D>>(
        args: BvhNodeBuildArgs<S, T, D>,
    ) -> Option<(BvhNodeBuildArgs<S, T, D>, BvhNodeBuildArgs<S, T, D>)> {
        let BvhNodeBuildArgs {
            shapes,
            indices,
            nodes,
            parent_index,
            depth,
            node_index,
            aabb_bounds,
            centroid_bounds,
        } = args;
        // If there is only one element left, don't split anymore
        if indices.len() == 1 {
            let shape_index = indices[0];
            nodes[0].write(BvhNode::Leaf {
                parent_index,
                shape_index: shape_index.0,
            });
            // Let the shape know the index of the node that represents it.
            shapes.set_node_index(shape_index, node_index);
            return None;
        }

        // Two shapes admit only one non-empty binary split, so skip bucket SAH evaluation.
        if indices.len() == 2 {
            let (child_l_indices, child_r_indices) = indices.split_at_mut(1);
            let child_l_aabb = shapes.get(child_l_indices[0]).aabb();
            let child_r_aabb = shapes.get(child_r_indices[0]).aabb();
            let child_l_index = node_index + 1;
            let child_r_index = child_l_index + 1;

            nodes[0].write(BvhNode::Node {
                parent_index,
                child_l_aabb,
                child_l_index,
                child_r_aabb,
                child_r_index,
            });

            let (l_nodes, r_nodes) = nodes[1..].split_at_mut(1);
            // Single-shape children immediately write leaves in `prep_build` without reading
            // `centroid_bounds`, so avoid redundant `center()` computation here.
            return Some((
                BvhNodeBuildArgs {
                    shapes,
                    indices: child_l_indices,
                    nodes: l_nodes,
                    parent_index: node_index,
                    depth: depth + 1,
                    node_index: child_l_index,
                    aabb_bounds: child_l_aabb,
                    centroid_bounds: child_l_aabb,
                },
                BvhNodeBuildArgs {
                    shapes,
                    indices: child_r_indices,
                    nodes: r_nodes,
                    parent_index: node_index,
                    depth: depth + 1,
                    node_index: child_r_index,
                    aabb_bounds: child_r_aabb,
                    centroid_bounds: child_r_aabb,
                },
            ));
        }

        // Find the axis along which the shapes are spread the most.
        let split_axis = centroid_bounds.largest_axis();
        let split_axis_size = centroid_bounds.max[split_axis] - centroid_bounds.min[split_axis];

        // The following `if` partitions `indices` for recursively calling `Bvh::build`.
        let (
            (child_l_aabb, child_l_centroid, child_l_indices),
            (child_r_aabb, child_r_centroid, child_r_indices),
        ) = if !split_axis_size.is_finite() || split_axis_size < T::epsilon() {
            // In this branch the shapes lie too close together (or span overflows) so that
            // splitting them into buckets is not sensible. Split the list of shapes in half.
            let (child_l_indices, child_r_indices) = indices.split_at_mut(indices.len() / 2);
            let (child_l_aabb, child_l_centroid) = joint_aabb_of_shapes(child_l_indices, shapes);
            let (child_r_aabb, child_r_centroid) = joint_aabb_of_shapes(child_r_indices, shapes);

            (
                (child_l_aabb, child_l_centroid, child_l_indices),
                (child_r_aabb, child_r_centroid, child_r_indices),
            )
        } else {
            BvhNode::build_buckets(
                shapes,
                indices,
                split_axis,
                split_axis_size,
                &centroid_bounds,
                &aabb_bounds,
            )
        };

        // Since the Bvh is a full binary tree, we can calculate exactly how many indices each side of the tree
        // will occupy with the formula 2 * (num_shapes) - 1.
        let left_len = child_l_indices.len() * 2 - 1;
        // Place the left child right after the current node.
        let child_l_index = node_index + 1;
        // Place the right child after all of the nodes in the tree under the left child.
        let child_r_index = child_l_index + left_len;

        // Construct the actual data structure and replace the dummy node.
        nodes[0].write(BvhNode::Node {
            parent_index,
            child_l_aabb,
            child_l_index,
            child_r_aabb,
            child_r_index,
        });

        // Remove the current node from the future build steps.
        let next_nodes = &mut nodes[1..];
        // Split the remaining nodes in the slice based on how many nodes we will need for each subtree.
        let (l_nodes, r_nodes) = next_nodes.split_at_mut(left_len);

        Some((
            BvhNodeBuildArgs {
                shapes,
                indices: child_l_indices,
                nodes: l_nodes,
                parent_index: node_index,
                depth: depth + 1,
                node_index: child_l_index,
                aabb_bounds: child_l_aabb,
                centroid_bounds: child_l_centroid,
            },
            BvhNodeBuildArgs {
                shapes,
                indices: child_r_indices,
                nodes: r_nodes,
                parent_index: node_index,
                depth: depth + 1,
                node_index: child_r_index,
                aabb_bounds: child_r_aabb,
                centroid_bounds: child_r_centroid,
            },
        ))
    }

    #[allow(clippy::type_complexity)]
    fn build_buckets<'a, S: BHShape<T, D>>(
        shapes: &Shapes<S>,
        indices: &'a mut [ShapeIndex],
        split_axis: usize,
        split_axis_size: T,
        centroid_bounds: &Aabb<T, D>,
        aabb_bounds: &Aabb<T, D>,
    ) -> (
        (Aabb<T, D>, Aabb<T, D>, &'a mut [ShapeIndex]),
        (Aabb<T, D>, Aabb<T, D>, &'a mut [ShapeIndex]),
    ) {
        // Use fixed size arrays of `Bucket`s, and thread local index assignment vectors.
        with_buckets(move |bucket_assignments| {
            let mut buckets = [Bucket::empty(); NUM_BUCKETS];
            for b in bucket_assignments.iter_mut() {
                b.clear();
            }

            let min_c = centroid_bounds.min[split_axis];
            let scale = (T::from(NUM_BUCKETS).unwrap() - T::from(0.01).unwrap()) / split_axis_size;

            // In this branch the `split_axis_size` is large enough to perform meaningful splits.
            // We start by assigning the shapes to `Bucket`s.
            for idx in indices.iter() {
                let shape = shapes.get(*idx);
                let shape_aabb = shape.aabb();
                let shape_center = shape_aabb.center();

                // Map the centroid offset onto `[0..NUM_BUCKETS)` using a single hoisted scale.
                let s = (shape_center[split_axis] - min_c) * scale;
                let bucket_num = s.to_i32().map_or_else(
                    || if s >= T::zero() { NUM_BUCKETS - 1 } else { 0 },
                    |b| b.clamp(0, (NUM_BUCKETS - 1) as i32) as usize,
                );

                // Extend the selected `Bucket` using the already-computed center.
                buckets[bucket_num].add_bounds(&shape_aabb, &shape_center);
                bucket_assignments[bucket_num].push(*idx);
            }

            let (min_bucket, child_l, child_r) =
                select_best_split(&buckets, aabb_bounds.surface_area());

            // Guard against degenerate float inputs where every shape lands on one side.
            let l_count = child_l.size;
            if l_count == 0 || l_count == indices.len() {
                let (child_l_indices, child_r_indices) = indices.split_at_mut(indices.len() / 2);
                let (child_l_aabb, child_l_centroid) =
                    joint_aabb_of_shapes(child_l_indices, shapes);
                let (child_r_aabb, child_r_centroid) =
                    joint_aabb_of_shapes(child_r_indices, shapes);
                return (
                    (child_l_aabb, child_l_centroid, child_l_indices),
                    (child_r_aabb, child_r_centroid, child_r_indices),
                );
            }

            // Copy contiguous bucket assignments back into `indices`.
            let (l_assignments, r_assignments) = bucket_assignments.split_at(min_bucket + 1);
            let (child_l_indices, child_r_indices) = indices.split_at_mut(l_count);

            let mut offset = 0;
            for group in l_assignments {
                let len = group.len();
                child_l_indices[offset..offset + len].copy_from_slice(group);
                offset += len;
            }
            let mut offset = 0;
            for group in r_assignments {
                let len = group.len();
                child_r_indices[offset..offset + len].copy_from_slice(group);
                offset += len;
            }

            (
                (child_l.aabb, child_l.centroid, child_l_indices),
                (child_r.aabb, child_r.centroid, child_r_indices),
            )
        })
    }

    /// Traverses the [`Bvh`] recursively and returns all shapes whose [`Aabb`] is
    /// intersected by the given [`Ray`].
    ///
    /// [`Aabb`]: crate::aabb::Aabb
    /// [`Bvh`]: crate::bvh::Bvh
    /// [`Ray`]: crate::ray::Ray
    ///
    pub(crate) fn traverse_recursive<Query: IntersectsAabb<T, D>, Shape: Bounded<T, D>>(
        nodes: &[BvhNode<T, D>],
        node_index: usize,
        shapes: &[Shape],
        query: &Query,
        indices: &mut Vec<usize>,
    ) {
        match nodes[node_index] {
            BvhNode::Node {
                ref child_l_aabb,
                child_l_index,
                ref child_r_aabb,
                child_r_index,
                ..
            } => {
                if query.intersects_aabb(child_l_aabb) {
                    BvhNode::traverse_recursive(nodes, child_l_index, shapes, query, indices);
                }
                if query.intersects_aabb(child_r_aabb) {
                    BvhNode::traverse_recursive(nodes, child_r_index, shapes, query, indices);
                }
            }
            BvhNode::Leaf { shape_index, .. } => {
                // Either we got to a non-root node recursively, in which case the caller
                // checked our AABB, or we are processing the root node, in which case we
                // need to check the AABB.
                if node_index != 0 || query.intersects_aabb(&shapes[shape_index].aabb()) {
                    indices.push(shape_index);
                }
            }
        }
    }

    /// Traverses the [`Bvh`] recursively and updates the given `best_candidate` with
    /// the nearest shape found so far.
    ///
    /// [`Aabb`]: crate::aabb::Aabb
    /// [`Bvh`]: crate::bvh::Bvh
    ///
    pub(crate) fn nearest_to_recursive<'a, Shape: Bounded<T, D> + PointDistance<T, D>>(
        nodes: &[BvhNode<T, D>],
        node_index: usize,
        query: nalgebra::Point<T, D>,
        shapes: &'a [Shape],
        best_candidate: &mut Option<(&'a Shape, T)>,
    ) {
        match nodes[node_index] {
            BvhNode::Node {
                ref child_l_aabb,
                child_l_index,
                ref child_r_aabb,
                child_r_index,
                ..
            } => {
                // Compute the min dist for both children
                let mut children = [
                    (child_l_index, child_l_aabb.min_distance_squared(query)),
                    (child_r_index, child_r_aabb.min_distance_squared(query)),
                ];

                // Sort children to go to the best candidate first and have a better chance of pruning
                if children[0].1 > children[1].1 {
                    children.swap(0, 1);
                }

                // Traverse children
                for (index, child_dist) in children {
                    // Node might contain a better shape: check it.
                    if best_candidate.is_none_or(|(_, best_dist)| child_dist < best_dist) {
                        Self::nearest_to_recursive(nodes, index, query, shapes, best_candidate);
                    }
                }
            }
            BvhNode::Leaf { shape_index, .. } => {
                // This leaf might contain a better shape: check it directly with its exact distance (squared).
                let dist = shapes[shape_index].distance_squared(query);

                if best_candidate.is_none_or(|(_, best_dist)| dist < best_dist) {
                    *best_candidate = Some((&shapes[shape_index], dist));
                }
            }
        }
    }
}

/// Shapes holds a mutable ptr to the slice of Shapes passed in to build. It is accessed only through a ShapeIndex.
/// These are a set of unique indices into Shapes that are generated at the start of the build process. Because they
/// are all unique they guarantee that access into Shapes is safe to do in parallel.
pub struct Shapes<'a, S> {
    ptr: *mut S,
    len: usize,
    marker: PhantomData<&'a S>,
}

/// Evaluates the `NUM_BUCKETS - 1` SAH split planes in `O(NUM_BUCKETS)` bucket joins using a
/// right-to-left suffix scan and a running left prefix.
fn select_best_split<T: BHValue, const D: usize>(
    buckets: &[Bucket<T, D>; NUM_BUCKETS],
    parent_surface_area: T,
) -> (usize, Bucket<T, D>, Bucket<T, D>) {
    let mut right = [Bucket::empty(); NUM_BUCKETS - 1];
    let mut acc_r = buckets[NUM_BUCKETS - 1];
    right[NUM_BUCKETS - 2] = acc_r;
    for i in (0..(NUM_BUCKETS - 2)).rev() {
        acc_r = Bucket::join_bucket(buckets[i + 1], &acc_r);
        right[i] = acc_r;
    }

    let mut min_bucket = 0;
    let mut min_cost = T::infinity();
    let mut best_l = Bucket::empty();
    let mut best_r = Bucket::empty();

    let divide_by_parent = !(parent_surface_area > T::zero() && parent_surface_area.is_finite());

    let mut acc_l = Bucket::empty();
    for (i, child_r) in right.into_iter().enumerate() {
        acc_l = Bucket::join_bucket(acc_l, &buckets[i]);
        let mut cost = T::from(acc_l.size).unwrap() * acc_l.aabb.surface_area()
            + T::from(child_r.size).unwrap() * child_r.aabb.surface_area();
        if divide_by_parent {
            cost /= parent_surface_area;
        }
        if cost < min_cost {
            min_bucket = i;
            min_cost = cost;
            best_l = acc_l;
            best_r = child_r;
        }
    }
    (min_bucket, best_l, best_r)
}

#[repr(transparent)]
#[derive(Copy, Clone, Debug)]
/// ShapeIndex represents an entry into the Shapes struct. It is used to help ensure that we are only accessing Shapes
/// with unique indices.
pub(crate) struct ShapeIndex(pub usize);

impl<S> Shapes<'_, S> {
    /// Calls set_bh_node_index on the Shape found at shape_index.
    pub(crate) fn set_node_index<T: BHValue, const D: usize>(
        &self,
        shape_index: ShapeIndex,
        node_index: usize,
    ) where
        S: BHShape<T, D>,
    {
        assert!(shape_index.0 < self.len);
        unsafe {
            self.ptr
                .add(shape_index.0)
                .as_mut()
                .unwrap()
                .set_bh_node_index(node_index);
        }
    }

    /// Returns a reference to the Shape found at shape_index.
    pub(crate) fn get<T: BHValue, const D: usize>(&self, shape_index: ShapeIndex) -> &S
    where
        S: BHShape<T, D>,
    {
        assert!(shape_index.0 < self.len);
        unsafe { self.ptr.add(shape_index.0).as_ref().unwrap() }
    }

    /// Creates a [`Shapes`] that inherits its lifetime from the slice.
    pub(crate) fn from_slice<T: BHValue, const D: usize>(slice: &mut [S]) -> Shapes<'_, S>
    where
        S: BHShape<T, D>,
    {
        Shapes {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
            marker: PhantomData,
        }
    }
}

unsafe impl<S: Send> Send for Shapes<'_, S> {}
unsafe impl<S> Sync for Shapes<'_, S> {}

/// Holds the arguments for calling build.
pub struct BvhNodeBuildArgs<'a, S, T: BHValue, const D: usize> {
    pub(crate) shapes: &'a Shapes<'a, S>,
    pub(crate) indices: &'a mut [ShapeIndex],
    pub(crate) nodes: &'a mut [MaybeUninit<BvhNode<T, D>>],
    pub(crate) parent_index: usize,
    pub(crate) depth: u32,
    pub(crate) node_index: usize,
    pub(crate) aabb_bounds: Aabb<T, D>,
    pub(crate) centroid_bounds: Aabb<T, D>,
}

impl<S, T: BHValue, const D: usize> BvhNodeBuildArgs<'_, S, T, D> {
    /// Finish building this portion of the bvh.
    pub fn build(self)
    where
        S: BHShape<T, D>,
    {
        BvhNode::<T, D>::build(self)
    }

    /// Finish building this portion of the bvh using a custom executor.
    pub fn build_with_executor(
        self,
        executor: impl FnMut(BvhNodeBuildArgs<'_, S, T, D>, BvhNodeBuildArgs<'_, S, T, D>),
    ) where
        S: BHShape<T, D>,
    {
        BvhNode::<T, D>::build_with_executor(self, executor)
    }

    /// Returns the number of nodes that are part of this build.
    pub fn node_count(&self) -> usize {
        self.indices.len()
    }

    /// Returns the current depth in the Bvh.
    pub fn depth(&self) -> usize {
        self.depth as usize
    }
}

impl<T: BHValue, const D: usize> PartialEq for BvhNode<T, D> {
    // TODO Consider also comparing [`Aabbs`]
    fn eq(&self, other: &BvhNode<T, D>) -> bool {
        match (self, other) {
            (
                &BvhNode::Node {
                    parent_index: self_parent_index,
                    child_l_index: self_child_l_index,
                    child_r_index: self_child_r_index,
                    ..
                },
                &BvhNode::Node {
                    parent_index: other_parent_index,
                    child_l_index: other_child_l_index,
                    child_r_index: other_child_r_index,
                    ..
                },
            ) => {
                self_parent_index == other_parent_index
                    && self_child_l_index == other_child_l_index
                    && self_child_r_index == other_child_r_index
            }
            (
                &BvhNode::Leaf {
                    parent_index: self_parent_index,
                    shape_index: self_shape_index,
                },
                &BvhNode::Leaf {
                    parent_index: other_parent_index,
                    shape_index: other_shape_index,
                },
            ) => self_parent_index == other_parent_index && self_shape_index == other_shape_index,
            _ => false,
        }
    }
}

impl<T: BHValue, const D: usize> BvhNode<T, D> {
    /// Returns the index of the parent node.
    pub fn parent(&self) -> usize {
        match *self {
            BvhNode::Node { parent_index, .. } | BvhNode::Leaf { parent_index, .. } => parent_index,
        }
    }

    /// Returns a mutable reference to the parent node index.
    pub fn parent_mut(&mut self) -> &mut usize {
        match *self {
            BvhNode::Node {
                ref mut parent_index,
                ..
            }
            | BvhNode::Leaf {
                ref mut parent_index,
                ..
            } => parent_index,
        }
    }

    /// Returns the index of the left child node.
    pub fn child_l(&self) -> usize {
        match *self {
            BvhNode::Node { child_l_index, .. } => child_l_index,
            _ => panic!("Tried to get the left child of a leaf node."),
        }
    }

    /// Returns the index of the left child node.
    pub fn child_l_mut(&mut self) -> &mut usize {
        match *self {
            BvhNode::Node {
                ref mut child_l_index,
                ..
            } => child_l_index,
            _ => panic!("Tried to get the left child of a leaf node."),
        }
    }

    /// Returns the `Aabb` of the right child node.
    pub fn child_l_aabb(&self) -> Aabb<T, D> {
        match *self {
            BvhNode::Node { child_l_aabb, .. } => child_l_aabb,
            _ => panic!(),
        }
    }

    /// Returns a mutable reference to the [`Aabb`] of the left child node.
    pub fn child_l_aabb_mut(&mut self) -> &mut Aabb<T, D> {
        match *self {
            BvhNode::Node {
                ref mut child_l_aabb,
                ..
            } => child_l_aabb,
            _ => panic!("Tried to get the left child's `Aabb` of a leaf node."),
        }
    }

    /// Returns the index of the right child node.
    pub fn child_r(&self) -> usize {
        match *self {
            BvhNode::Node { child_r_index, .. } => child_r_index,
            _ => panic!("Tried to get the right child of a leaf node."),
        }
    }

    /// Returns the index of the right child node.
    pub fn child_r_mut(&mut self) -> &mut usize {
        match *self {
            BvhNode::Node {
                ref mut child_r_index,
                ..
            } => child_r_index,
            _ => panic!("Tried to get the right child of a leaf node."),
        }
    }

    /// Returns the [`Aabb`] of the right child node.
    pub fn child_r_aabb(&self) -> Aabb<T, D> {
        match *self {
            BvhNode::Node { child_r_aabb, .. } => child_r_aabb,
            _ => panic!(),
        }
    }

    /// Returns a mutable reference to the [`Aabb`] of the right child node.
    pub fn child_r_aabb_mut(&mut self) -> &mut Aabb<T, D> {
        match *self {
            BvhNode::Node {
                ref mut child_r_aabb,
                ..
            } => child_r_aabb,
            _ => panic!("Tried to get the right child's `Aabb` of a leaf node."),
        }
    }

    /// Gets the [`Aabb`] for a [`BvhNode`].
    /// Returns the shape's [`Aabb`] for leaves, and the joined [`Aabb`] of
    /// the two children's [`Aabb`]'s for non-leaves.
    pub fn get_node_aabb<Shape: BHShape<T, D>>(&self, shapes: &[Shape]) -> Aabb<T, D> {
        match *self {
            BvhNode::Node {
                child_l_aabb,
                child_r_aabb,
                ..
            } => child_l_aabb.join(&child_r_aabb),
            BvhNode::Leaf { shape_index, .. } => shapes[shape_index].aabb(),
        }
    }

    /// Returns the index of the shape contained within the node if is a leaf,
    /// or [`None`] if it is an interior node.
    pub fn shape_index(&self) -> Option<usize> {
        match *self {
            BvhNode::Leaf { shape_index, .. } => Some(shape_index),
            _ => None,
        }
    }

    /// Returns the index of the shape contained within the node if is a leaf,
    /// or `None` if it is an interior node.
    pub fn shape_index_mut(&mut self) -> Option<&mut usize> {
        match *self {
            BvhNode::Leaf {
                ref mut shape_index,
                ..
            } => Some(shape_index),
            _ => None,
        }
    }

    /// Returns `true` if the node is a leaf node.
    pub fn is_leaf(&self) -> bool {
        matches!(self, Self::Leaf { .. })
    }
}

#[cfg(test)]
mod tests {
    use nalgebra::Point3;

    use super::*;

    fn brute_force_select_best_split<T: BHValue, const D: usize>(
        buckets: &[Bucket<T, D>; NUM_BUCKETS],
        parent_surface_area: T,
    ) -> (usize, Bucket<T, D>, Bucket<T, D>) {
        let mut min_bucket = 0;
        let mut min_cost = T::infinity();
        let mut best_l = Bucket::empty();
        let mut best_r = Bucket::empty();
        for i in 0..(NUM_BUCKETS - 1) {
            let (l_buckets, r_buckets) = buckets.split_at(i + 1);
            let child_l = l_buckets.iter().fold(Bucket::empty(), Bucket::join_bucket);
            let child_r = r_buckets.iter().fold(Bucket::empty(), Bucket::join_bucket);
            let cost = (T::from(child_l.size).unwrap() * child_l.aabb.surface_area()
                + T::from(child_r.size).unwrap() * child_r.aabb.surface_area())
                / parent_surface_area;
            if cost < min_cost {
                min_bucket = i;
                min_cost = cost;
                best_l = child_l;
                best_r = child_r;
            }
        }
        (min_bucket, best_l, best_r)
    }

    fn make_bucket(size: usize, min: [f32; 3], max: [f32; 3]) -> Bucket<f32, 3> {
        if size == 0 {
            return Bucket::empty();
        }
        let aabb = Aabb::with_bounds(
            Point3::new(min[0], min[1], min[2]),
            Point3::new(max[0], max[1], max[2]),
        );
        let center = aabb.center();
        Bucket {
            size,
            aabb,
            centroid: Aabb::with_bounds(center, center),
        }
    }

    #[test]
    fn test_select_best_split_matches_quadratic_across_split_positions() {
        // Construct configurations whose optimal split lands at each of the 5 split planes (0..=4),
        // including sparse/empty interior buckets.
        let cases: [([Bucket<f32, 3>; NUM_BUCKETS], usize); 5] = [
            // Best split at 0: bucket 0 isolated far left, buckets 1..=5 clustered right.
            (
                [
                    make_bucket(1, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
                    make_bucket(4, [100.0, 0.0, 0.0], [101.0, 1.0, 1.0]),
                    make_bucket(4, [101.0, 0.0, 0.0], [102.0, 1.0, 1.0]),
                    make_bucket(0, [0.0; 3], [0.0; 3]),
                    make_bucket(4, [102.0, 0.0, 0.0], [103.0, 1.0, 1.0]),
                    make_bucket(4, [103.0, 0.0, 0.0], [104.0, 1.0, 1.0]),
                ],
                0,
            ),
            // Best split at 1: gap between buckets 1 and 2.
            (
                [
                    make_bucket(3, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
                    make_bucket(3, [1.0, 0.0, 0.0], [2.0, 1.0, 1.0]),
                    make_bucket(5, [100.0, 0.0, 0.0], [101.0, 1.0, 1.0]),
                    make_bucket(5, [101.0, 0.0, 0.0], [102.0, 1.0, 1.0]),
                    make_bucket(5, [102.0, 0.0, 0.0], [103.0, 1.0, 1.0]),
                    make_bucket(5, [103.0, 0.0, 0.0], [104.0, 1.0, 1.0]),
                ],
                1,
            ),
            // Best split at 2: balanced gap between 2 and 3.
            (
                [
                    make_bucket(4, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
                    make_bucket(4, [1.0, 0.0, 0.0], [2.0, 1.0, 1.0]),
                    make_bucket(4, [2.0, 0.0, 0.0], [3.0, 1.0, 1.0]),
                    make_bucket(4, [100.0, 0.0, 0.0], [101.0, 1.0, 1.0]),
                    make_bucket(4, [101.0, 0.0, 0.0], [102.0, 1.0, 1.0]),
                    make_bucket(4, [102.0, 0.0, 0.0], [103.0, 1.0, 1.0]),
                ],
                2,
            ),
            // Best split at 3: gap between 3 and 4.
            (
                [
                    make_bucket(5, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
                    make_bucket(5, [1.0, 0.0, 0.0], [2.0, 1.0, 1.0]),
                    make_bucket(5, [2.0, 0.0, 0.0], [3.0, 1.0, 1.0]),
                    make_bucket(5, [3.0, 0.0, 0.0], [4.0, 1.0, 1.0]),
                    make_bucket(3, [100.0, 0.0, 0.0], [101.0, 1.0, 1.0]),
                    make_bucket(3, [101.0, 0.0, 0.0], [102.0, 1.0, 1.0]),
                ],
                3,
            ),
            // Best split at 4: bucket 5 isolated far right.
            (
                [
                    make_bucket(4, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
                    make_bucket(0, [0.0; 3], [0.0; 3]),
                    make_bucket(4, [1.0, 0.0, 0.0], [2.0, 1.0, 1.0]),
                    make_bucket(4, [2.0, 0.0, 0.0], [3.0, 1.0, 1.0]),
                    make_bucket(4, [3.0, 0.0, 0.0], [4.0, 1.0, 1.0]),
                    make_bucket(1, [100.0, 0.0, 0.0], [101.0, 1.0, 1.0]),
                ],
                4,
            ),
        ];

        for (buckets, expected_split) in cases {
            let parent_aabb = buckets
                .iter()
                .fold(Aabb::empty(), |acc, b| acc.join(&b.aabb));
            let parent_sa = parent_aabb.surface_area();

            let (opt_i, opt_l, opt_r) = select_best_split(&buckets, parent_sa);
            let (ref_i, ref_l, ref_r) = brute_force_select_best_split(&buckets, parent_sa);

            assert_eq!(opt_i, expected_split);
            assert_eq!(opt_i, ref_i);
            assert_eq!(opt_l.size, ref_l.size);
            assert_eq!(opt_r.size, ref_r.size);
            assert_eq!(opt_l.aabb, ref_l.aabb);
            assert_eq!(opt_r.aabb, ref_r.aabb);
            assert_eq!(opt_l.centroid, ref_l.centroid);
            assert_eq!(opt_r.centroid, ref_r.centroid);
        }
    }

    #[test]
    fn test_select_best_split_degenerate_parent_surface_area() {
        let buckets = [
            make_bucket(2, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
            make_bucket(0, [0.0; 3], [0.0; 3]),
            make_bucket(0, [0.0; 3], [0.0; 3]),
            make_bucket(0, [0.0; 3], [0.0; 3]),
            make_bucket(0, [0.0; 3], [0.0; 3]),
            make_bucket(2, [10.0, 0.0, 0.0], [11.0, 1.0, 1.0]),
        ];

        for parent_sa in [0.0_f32, f32::INFINITY] {
            let (opt_i, opt_l, opt_r) = select_best_split(&buckets, parent_sa);
            let (ref_i, ref_l, ref_r) = brute_force_select_best_split(&buckets, parent_sa);
            assert_eq!(opt_i, ref_i);
            assert_eq!(opt_l.size, ref_l.size);
            assert_eq!(opt_r.size, ref_r.size);
            assert_eq!(opt_l.aabb, ref_l.aabb);
            assert_eq!(opt_r.aabb, ref_r.aabb);
        }
    }
}
