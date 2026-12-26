//! This module defines [`Bvh`] and [`BvhNode`] and functions for building and traversing it.
//!
//! [`Bvh`]: crate::bvh::Bvh
//! [`BvhNode`]: crate::bvh::BvhNode
//!
use alloc::vec::Vec;
use core::fmt;
use core::{mem::MaybeUninit, slice};

use super::{
    BvhNode, BvhNodeBuildArgs, ChildDistanceTraverseIterator, DistanceTraverseIterator, ShapeIndex,
    Shapes,
};
use crate::aabb::{Aabb, Bounded, IntersectsAabb};
use crate::bounding_hierarchy::{BHShape, BHValue, BoundingHierarchy};
use crate::bvh::iter::BvhTraverseIterator;
use crate::point_query::PointDistance;
use crate::ray::Ray;
use crate::utils::joint_aabb_of_shapes;

/// The [`Bvh`] data structure. Contains the list of [`BvhNode`]s.
///
/// [`Bvh`]: crate::bvh::Bvh
///
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Bvh<T: BHValue, const D: usize> {
    /// The list of nodes of the [`Bvh`].
    ///
    /// [`Bvh`]: crate::bvh::Bvh
    ///
    pub nodes: Vec<BvhNode<T, D>>,
}

impl<T: BHValue, const D: usize> Bvh<T, D> {
    /// Creates a new [`Bvh`] from the `shapes` slice.
    ///
    /// [`Bvh`]: crate::bvh::Bvh
    ///
    pub fn build<Shape: BHShape<T, D>>(shapes: &mut [Shape]) -> Bvh<T, D> {
        Self::build_with_executor(shapes, |left, right| {
            left.build();
            right.build();
        })
    }

    /// Creates a new [`Bvh`] from the `shapes` slice.
    /// The executor parameter allows you to parallelize the build of the [`Bvh`]. Using something like rayon::join.
    /// You must call either build or build_with_executor on both arguments in order to succesfully complete the build.
    ///
    /// # Panics
    ///
    /// Panics if the executor does not build every subtree it is given, for example when it drops
    /// or `mem::forget`s one of the [`BvhNodeBuildArgs`].
    ///
    /// The executor may run subtrees on other threads, so the shapes must be [`Send`]:
    ///
    /// ```compile_fail
    /// use bvh::aabb::{Aabb, Bounded};
    /// use bvh::bounding_hierarchy::BHShape;
    /// use bvh::bvh::Bvh;
    /// use nalgebra::Point3;
    /// use std::rc::Rc;
    ///
    /// struct Shape {
    ///     pos: Point3<f32>,
    ///     index: usize,
    ///     _not_send: Rc<()>,
    /// }
    /// impl Bounded<f32, 3> for Shape {
    ///     fn aabb(&self) -> Aabb<f32, 3> {
    ///         Aabb::with_bounds(self.pos, self.pos)
    ///     }
    /// }
    /// impl BHShape<f32, 3> for Shape {
    ///     fn set_bh_node_index(&mut self, index: usize) {
    ///         self.index = index;
    ///     }
    ///     fn bh_node_index(&self) -> usize {
    ///         self.index
    ///     }
    /// }
    /// let mut shapes = vec![
    ///     Shape { pos: Point3::new(0.0, 0.0, 0.0), index: 0, _not_send: Rc::new(()) },
    ///     Shape { pos: Point3::new(1.0, 0.0, 0.0), index: 0, _not_send: Rc::new(()) },
    /// ];
    /// Bvh::build_with_executor(&mut shapes, |l, r| {
    ///     std::thread::scope(|s| {
    ///         s.spawn(move || l.build());
    ///         r.build();
    ///     });
    /// });
    /// ```
    ///
    /// [`Bvh`]: crate::bvh::Bvh
    /// [`BvhNodeBuildArgs`]: crate::bvh::BvhNodeBuildArgs
    ///
    pub fn build_with_executor<Shape: BHShape<T, D>>(
        shapes: &mut [Shape],
        executor: impl FnMut(BvhNodeBuildArgs<Shape, T, D>, BvhNodeBuildArgs<Shape, T, D>),
    ) -> Bvh<T, D> {
        if shapes.is_empty() {
            return Bvh { nodes: Vec::new() };
        }

        let mut indices = (0..shapes.len())
            .map(ShapeIndex)
            .collect::<Vec<ShapeIndex>>();
        let expected_node_count = shapes.len() * 2 - 1;
        let mut nodes = Vec::with_capacity(expected_node_count);

        let uninit_slice = unsafe {
            slice::from_raw_parts_mut(
                nodes.as_mut_ptr() as *mut MaybeUninit<BvhNode<T, D>>,
                expected_node_count,
            )
        };
        let shapes = Shapes::from_slice(shapes);
        let (aabb, centroid) = joint_aabb_of_shapes(&indices, &shapes);
        BvhNode::build_with_executor(
            BvhNodeBuildArgs {
                shapes: &shapes,
                indices: &mut indices,
                nodes: uninit_slice,
                parent_index: 0,
                depth: 0,
                node_index: 0,
                aabb_bounds: aabb,
                centroid_bounds: centroid,
            },
            executor,
        );

        // Every node is written when every leaf is written. Check this before treating the
        // uninitialized nodes as initialized. Panicking here drops nothing that needs dropping,
        // because `nodes` still has length 0 and `BvhNode` has no `Drop`.
        assert!(
            shapes.all_leaves_built(),
            "build_with_executor: the executor did not build every subtree it was given"
        );

        // SAFETY
        // The vec is allocated with this capacity above and is only mutated through slice methods so
        // it is guaranteed that the allocated size has not changed. All `expected_node_count` nodes
        // are initialized, because every leaf was written (checked above).
        unsafe {
            nodes.set_len(expected_node_count);
        }
        Bvh { nodes }
    }

    /// Traverses the [`Bvh`].
    /// Returns a subset of `shapes`, in which the [`Aabb`]s of the elements were hit by [`Ray`].
    ///
    /// [`Bvh`]: crate::bvh::Bvh
    /// [`Aabb`]: crate::aabb::Aabb
    ///
    pub fn traverse<'a, Query: IntersectsAabb<T, D>, Shape: Bounded<T, D>>(
        &'a self,
        query: &Query,
        shapes: &'a [Shape],
    ) -> Vec<&'a Shape> {
        if self.nodes.is_empty() {
            // There won't be a 0th node_index.
            return Vec::new();
        }
        let mut indices = Vec::new();
        BvhNode::traverse_recursive(&self.nodes, 0, shapes, query, &mut indices);
        indices
            .iter()
            .map(|index| &shapes[*index])
            .collect::<Vec<_>>()
    }

    /// Creates a [`BvhTraverseIterator`] to traverse the [`Bvh`].
    /// Returns a subset of `shapes`, in which the [`Aabb`]s of the elements for which
    /// [`IntersectsAabb::intersects_aabb`] returns `true`.
    ///
    /// [`Bvh`]: crate::bvh::Bvh
    /// [`Aabb`]: crate::aabb::Aabb
    ///
    pub fn traverse_iterator<'bvh, 'shape, Query: IntersectsAabb<T, D>, Shape: Bounded<T, D>>(
        &'bvh self,
        query: &'bvh Query,
        shapes: &'shape [Shape],
    ) -> BvhTraverseIterator<'bvh, 'shape, T, D, Query, Shape> {
        BvhTraverseIterator::new(self, query, shapes)
    }

    /// Creates a [`DistanceTraverseIterator`] to traverse the [`Bvh`].
    /// Returns a subset of `Shape`, in which the [`Aabb`]s of the elements were hit by [`Ray`].
    /// Return in order from nearest to farthest for ray.
    ///
    /// Time complexity: for first `O(log(n))`, for all `O(n*log(n))`
    ///
    /// [`Bvh`]: crate::bvh::Bvh
    /// [`Aabb`]: crate::aabb::Aabb
    ///
    pub fn nearest_traverse_iterator<'bvh, 'shape, Shape: Bounded<T, D>>(
        &'bvh self,
        ray: &'bvh Ray<T, D>,
        shapes: &'shape [Shape],
    ) -> DistanceTraverseIterator<'bvh, 'shape, T, D, Shape, true> {
        DistanceTraverseIterator::new(self, ray, shapes)
    }

    /// Creates a [`DistanceTraverseIterator`] to traverse the [`Bvh`].
    /// Returns a subset of `Shape`, in which the [`Aabb`]s of the elements were hit by [`Ray`].
    /// Return in order from farthest to nearest for ray.
    ///
    /// Time complexity: for first `O(log(n))`, for all `O(n*log(n))`.
    ///
    /// [`Bvh`]: crate::bvh::Bvh
    /// [`Aabb`]: crate::aabb::Aabb
    ///
    pub fn farthest_traverse_iterator<'bvh, 'shape, Shape: Bounded<T, D>>(
        &'bvh self,
        ray: &'bvh Ray<T, D>,
        shapes: &'shape [Shape],
    ) -> DistanceTraverseIterator<'bvh, 'shape, T, D, Shape, false> {
        DistanceTraverseIterator::new(self, ray, shapes)
    }

    /// Creates a [`ChildDistanceTraverseIterator`] to traverse the [`Bvh`].
    /// Returns a subset of `Shape`, in which the [`Aabb`]s of the elements were hit by [`Ray`].
    /// Return in order from nearest to farthest for ray.
    ///
    /// This is a best-effort function that orders interior parent nodes before ordering child
    /// nodes, so the output is not necessarily perfectly sorted.
    ///
    /// So the output is not necessarily perfectly sorted if the children of any node overlap.
    ///
    /// Time complexity: for first `O(log(n))`, for all `O(n)`.
    ///
    /// [`Bvh`]: crate::bvh::Bvh
    /// [`Aabb`]: crate::aabb::Aabb
    ///
    pub fn nearest_child_traverse_iterator<'bvh, 'shape, Shape: Bounded<T, D>>(
        &'bvh self,
        ray: &'bvh Ray<T, D>,
        shapes: &'shape [Shape],
    ) -> ChildDistanceTraverseIterator<'bvh, 'shape, T, D, Shape, true> {
        ChildDistanceTraverseIterator::new(self, ray, shapes)
    }

    /// Creates a [`ChildDistanceTraverseIterator`] to traverse the [`Bvh`].
    /// Returns a subset of `Shape`, in which the [`Aabb`]s of the elements were hit by [`Ray`].
    /// Return in order from farthest to nearest for ray.
    ///
    /// This is a best-effort function that orders interior parent nodes before ordering child
    /// nodes, so the output is not necessarily perfectly sorted.
    ///
    /// So the output is not necessarily perfectly sorted if the children of any node overlap.
    ///
    /// Time complexity: for first `O(log(n))`, for all `O(n)`.
    ///
    /// [`Bvh`]: crate::bvh::Bvh
    /// [`Aabb`]: crate::aabb::Aabb
    ///
    pub fn farthest_child_traverse_iterator<'bvh, 'shape, Shape: Bounded<T, D>>(
        &'bvh self,
        ray: &'bvh Ray<T, D>,
        shapes: &'shape [Shape],
    ) -> ChildDistanceTraverseIterator<'bvh, 'shape, T, D, Shape, false> {
        ChildDistanceTraverseIterator::new(self, ray, shapes)
    }

    /// Traverses the [`Bvh`].
    /// Returns the nearest shape to the query point and the distance to it.
    ///
    ///
    /// [`Bvh`]: crate::bvh::Bvh
    /// [`Aabb`]: crate::aabb::Aabb
    ///
    pub fn nearest_to<'a, Shape: Bounded<T, D> + PointDistance<T, D>>(
        &self,
        origin: nalgebra::Point<T, D>,
        shapes: &'a [Shape],
    ) -> Option<(&'a Shape, T)> {
        if self.nodes.is_empty() {
            return None;
        }

        let mut best_candidate = None;
        BvhNode::nearest_to_recursive(&self.nodes, 0, origin, shapes, &mut best_candidate);

        // Return the best shape and its distance. We had a distance squared previously.
        best_candidate.map(|best| (best.0, best.1.sqrt()))
    }

    /// Prints the [`Bvh`] in a tree-like visualization.
    ///
    /// [`Bvh`]: crate::bvh::Bvh
    ///
    #[cfg(feature = "std")]
    pub fn pretty_print(&self) {
        use std::{println, string::String};

        let nodes = &self.nodes;
        fn print_node<T: BHValue, const D: usize>(
            nodes: &[BvhNode<T, D>],
            node_index: usize,
            depth: usize,
        ) {
            match nodes[node_index] {
                BvhNode::Node {
                    child_l_index,
                    child_r_index,
                    child_l_aabb,
                    child_r_aabb,
                    ..
                } => {
                    let padding: String = " ".repeat(depth);
                    println!("{padding}child_l {child_l_aabb}");
                    print_node(nodes, child_l_index, depth + 1);
                    println!("{padding}child_r {child_r_aabb}");
                    print_node(nodes, child_r_index, depth + 1);
                }
                BvhNode::Leaf { shape_index, .. } => {
                    let padding: String = " ".repeat(depth);
                    println!("{padding}shape\t{shape_index:?}");
                }
            }
        }
        print_node(nodes, 0, 0);
    }

    /// Verifies that the node at index `node_index` lies inside `expected_outer_aabb`,
    /// its parent index is equal to `expected_parent_index`, its depth is equal to
    /// `expected_depth`. Increases `node_count` by the number of visited nodes.
    fn is_consistent_subtree<Shape: BHShape<T, D>>(
        &self,
        node_index: usize,
        expected_parent_index: usize,
        expected_outer_aabb: &Aabb<T, D>,
        node_count: &mut usize,
        shapes: &[Shape],
    ) -> bool {
        *node_count += 1;
        match self.nodes[node_index] {
            BvhNode::Node {
                parent_index,
                child_l_index,
                child_l_aabb,
                child_r_index,
                child_r_aabb,
            } => {
                let correct_parent_index = expected_parent_index == parent_index;
                let left_aabb_in_parent =
                    expected_outer_aabb.approx_contains_aabb_eps(&child_l_aabb, T::epsilon());
                let right_aabb_in_parent =
                    expected_outer_aabb.approx_contains_aabb_eps(&child_r_aabb, T::epsilon());
                let left_subtree_consistent = self.is_consistent_subtree(
                    child_l_index,
                    node_index,
                    &child_l_aabb,
                    node_count,
                    shapes,
                );
                let right_subtree_consistent = self.is_consistent_subtree(
                    child_r_index,
                    node_index,
                    &child_r_aabb,
                    node_count,
                    shapes,
                );

                correct_parent_index
                    && left_aabb_in_parent
                    && right_aabb_in_parent
                    && left_subtree_consistent
                    && right_subtree_consistent
            }
            BvhNode::Leaf {
                parent_index,
                shape_index,
            } => {
                let correct_parent_index = expected_parent_index == parent_index;
                let shape_aabb = shapes[shape_index].aabb();
                let shape_aabb_in_parent =
                    expected_outer_aabb.approx_contains_aabb_eps(&shape_aabb, T::epsilon());

                correct_parent_index && shape_aabb_in_parent
            }
        }
    }

    /// Checks if all children of a node have the correct parent index, and that there is no
    /// detached subtree. Also checks if the `Aabb` hierarchy is consistent.
    pub fn is_consistent<Shape: BHShape<T, D>>(&self, shapes: &[Shape]) -> bool {
        if self.nodes.is_empty() {
            // There is no node_index=0.
            return true;
        }

        // The root node of the bvh is not bounded by anything.
        let space = Aabb::infinite();

        // The counter for all nodes.
        let mut node_count = 0;
        let subtree_consistent = self.is_consistent_subtree(0, 0, &space, &mut node_count, shapes);

        // Check if all nodes have been counted from the root node.
        // If this is false, it means we have a detached subtree.
        let is_connected = node_count == self.nodes.len();
        subtree_consistent && is_connected
    }

    /// Assert version of `is_consistent_subtree`.
    fn assert_consistent_subtree<Shape: BHShape<T, D>>(
        &self,
        node_index: usize,
        expected_parent_index: usize,
        expected_outer_aabb: &Aabb<T, D>,
        node_count: &mut usize,
        shapes: &[Shape],
    ) where
        T: fmt::Display,
    {
        *node_count += 1;
        let node = &self.nodes[node_index];

        let parent = node.parent();
        assert_eq!(
            expected_parent_index, parent,
            "Wrong parent index. Expected: {expected_parent_index}; Actual: {parent}"
        );

        match *node {
            BvhNode::Node {
                child_l_index,
                child_l_aabb,
                child_r_index,
                child_r_aabb,
                ..
            } => {
                assert!(
                    expected_outer_aabb.approx_contains_aabb_eps(&child_l_aabb, T::epsilon()),
                    "Left child lies outside the expected bounds.
                         \tBounds: {expected_outer_aabb}
                         \tLeft child: {child_l_aabb}"
                );
                assert!(
                    expected_outer_aabb.approx_contains_aabb_eps(&child_r_aabb, T::epsilon()),
                    "Right child lies outside the expected bounds.
                         \tBounds: {expected_outer_aabb}
                         \tRight child: {child_r_aabb}"
                );
                self.assert_consistent_subtree(
                    child_l_index,
                    node_index,
                    &child_l_aabb,
                    node_count,
                    shapes,
                );
                self.assert_consistent_subtree(
                    child_r_index,
                    node_index,
                    &child_r_aabb,
                    node_count,
                    shapes,
                );
            }
            BvhNode::Leaf { shape_index, .. } => {
                let shape_aabb = shapes[shape_index].aabb();
                assert!(
                    expected_outer_aabb.approx_contains_aabb_eps(&shape_aabb, T::epsilon()),
                    "Shape's Aabb lies outside the expected bounds.\n\tBounds: {expected_outer_aabb}\n\tShape: {shape_aabb}"
                );
            }
        }
    }

    /// Assert version of `is_consistent`.
    pub fn assert_consistent<Shape: BHShape<T, D>>(&self, shapes: &[Shape])
    where
        T: fmt::Display,
    {
        if self.nodes.is_empty() {
            // There is no node_index=0.
            return;
        }

        // The root node of the bvh is not bounded by anything.
        let space = Aabb::infinite();

        // The counter for all nodes.
        let mut node_count = 0;
        self.assert_consistent_subtree(0, 0, &space, &mut node_count, shapes);

        // Check if all nodes have been counted from the root node.
        // If this is false, it means we have a detached subtree.
        assert_eq!(node_count, self.nodes.len(), "Detached subtree");
    }

    /// Check that the `Aabb`s in the `Bvh` are tight, which means, that parent `Aabb`s are not
    /// larger than they should be. This function checks, whether the children of node `node_index`
    /// lie inside `outer_aabb`.
    pub fn assert_tight_subtree(&self, node_index: usize, outer_aabb: &Aabb<T, D>) {
        if let BvhNode::Node {
            child_l_index,
            child_l_aabb,
            child_r_index,
            child_r_aabb,
            ..
        } = self.nodes[node_index]
        {
            let joint_aabb = child_l_aabb.join(&child_r_aabb);
            // Aabb's are joined by selecting the min/max of coordinates on each axis,
            // which doesn't involve rounding errors. This is equally true here and
            // inside the BVH implementation. Therefore, we can assert exact equality.
            assert_eq!(&joint_aabb, outer_aabb);
            self.assert_tight_subtree(child_l_index, &child_l_aabb);
            self.assert_tight_subtree(child_r_index, &child_r_aabb);
        }
    }

    /// Check that the `Aabb`s in the `Bvh` are tight, which means, that parent `Aabb`s are not
    /// larger than they should be.
    pub fn assert_tight(&self) {
        if self.nodes.is_empty() {
            // There is no node_index=0.
            return;
        }
        // When starting to check whether the `Bvh` is tight, we cannot provide a minimum
        // outer `Aabb`, therefore we compute the correct one in this instance.
        if let BvhNode::Node {
            child_l_aabb,
            child_r_aabb,
            ..
        } = self.nodes[0]
        {
            let joint_aabb = child_l_aabb.join(&child_r_aabb);
            self.assert_tight_subtree(0, &joint_aabb);
        }
    }
}

impl<T: BHValue + fmt::Display, const D: usize> BoundingHierarchy<T, D> for Bvh<T, D> {
    fn build<Shape: BHShape<T, D>>(shapes: &mut [Shape]) -> Bvh<T, D> {
        Bvh::build(shapes)
    }

    fn traverse<'a, Query: IntersectsAabb<T, D>, Shape: Bounded<T, D>>(
        &'a self,
        query: &Query,
        shapes: &'a [Shape],
    ) -> Vec<&'a Shape> {
        self.traverse(query, shapes)
    }

    fn nearest_to<'a, Shape: BHShape<T, D> + PointDistance<T, D>>(
        &'a self,
        query: nalgebra::Point<T, D>,
        shapes: &'a [Shape],
    ) -> Option<(&'a Shape, T)> {
        self.nearest_to(query, shapes)
    }

    #[cfg(feature = "std")]
    fn pretty_print(&self) {
        self.pretty_print();
    }

    fn build_with_executor<
        Shape: BHShape<T, D>,
        Executor: FnMut(BvhNodeBuildArgs<'_, Shape, T, D>, BvhNodeBuildArgs<'_, Shape, T, D>),
    >(
        shapes: &mut [Shape],
        executor: Executor,
    ) -> Self {
        Bvh::build_with_executor(shapes, executor)
    }
}

/// Rayon based executor
#[cfg(feature = "rayon")]
pub fn rayon_executor<S, T: Send + BHValue, const D: usize>(
    left: BvhNodeBuildArgs<S, T, D>,
    right: BvhNodeBuildArgs<S, T, D>,
) where
    S: BHShape<T, D> + Send,
{
    // 64 was found experimentally. Calling join() has overhead that makes the build slower without this.
    if left.node_count() + right.node_count() < 64 {
        left.build();
        right.build();
    } else {
        rayon::join(
            || left.build_with_executor(rayon_executor),
            || right.build_with_executor(rayon_executor),
        );
    }
}
