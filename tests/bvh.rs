//! Tests extracted from `bvh_impl.rs`.

use bvh::bounding_hierarchy::BoundingHierarchy;
use bvh_testutil::{
    TBvh3, TBvhNode3, TPoint3, TRay3, TVector3, UnitBox, build_empty_bh, build_some_bh,
    nearest_to_some_bh, traverse_some_bh,
};

/// Tests whether the building procedure succeeds in not failing.
#[test]
fn test_build_bvh() {
    build_some_bh::<TBvh3>();
}

#[test]
fn test_empty_bvh_is_consistent() {
    let (shapes, bvh) = build_empty_bh::<TBvh3>();
    bvh.assert_consistent(&shapes);
    assert!(bvh.is_consistent(&shapes));
}

#[test]
fn test_empty_bvh_is_tight() {
    let (_, bvh) = build_empty_bh::<TBvh3>();
    bvh.assert_tight();
}

/// Runs some primitive tests for intersections of a ray with a fixed scene given as a [`Bvh`].
#[test]
fn test_traverse_bvh() {
    traverse_some_bh::<TBvh3>();
}

/// Runs some primitive tests for distance query of a point with a fixed scene given as a [`Bvh`].
#[test]
fn test_nearest_to_bvh() {
    nearest_to_some_bh::<TBvh3>();
}

/// Verify contents of the bounding hierarchy for a fixed scene structure
#[test]
fn test_bvh_shape_indices() {
    use std::collections::HashSet;

    let (all_shapes, bh) = build_some_bh::<TBvh3>();

    // It should find all shape indices.
    let expected_shapes: HashSet<_> = (0..all_shapes.len()).collect();
    let mut found_shapes = HashSet::new();

    for node in bh.nodes.iter() {
        match *node {
            TBvhNode3::Node { .. } => {
                assert_eq!(node.shape_index(), None);
            }
            TBvhNode3::Leaf { .. } => {
                found_shapes.insert(
                    node.shape_index()
                        .expect("getting a shape index from a leaf node"),
                );
            }
        }
    }

    assert_eq!(expected_shapes, found_shapes);
}

#[test]
#[cfg(feature = "rayon")]
/// Tests whether the building procedure succeeds in not failing.
fn test_build_bvh_rayon() {
    use bvh_testutil::build_some_bh_rayon;

    build_some_bh_rayon::<TBvh3>();
}

#[test]
#[cfg(feature = "rayon")]
/// Runs some primitive tests for intersections of a ray with a fixed scene given as a [`Bvh`].
fn test_traverse_bvh_rayon() {
    use bvh_testutil::traverse_some_bh_rayon;

    traverse_some_bh_rayon::<TBvh3>();
}

#[test]
#[cfg(feature = "rayon")]
/// Verify contents of the bounding hierarchy for a fixed scene structure
fn test_bvh_shape_indices_rayon() {
    use std::collections::HashSet;

    use bvh_testutil::build_some_bh_rayon;

    let (all_shapes, bh) = build_some_bh_rayon::<TBvh3>();

    // It should find all shape indices.
    let expected_shapes: HashSet<_> = (0..all_shapes.len()).collect();
    let mut found_shapes = HashSet::new();

    for node in bh.nodes.iter() {
        match *node {
            TBvhNode3::Node { .. } => {
                assert_eq!(node.shape_index(), None);
            }
            TBvhNode3::Leaf { .. } => {
                found_shapes.insert(
                    node.shape_index()
                        .expect("getting a shape index from a leaf node"),
                );
            }
        }
    }

    assert_eq!(expected_shapes, found_shapes);
}

/// A single-node BVH is special, since the root node is a leaf node. Make sure
/// the root node isn't unconditionally returned when it isn't intersected.
#[test]
fn test_traverse_one_node_bvh_no_intersection() {
    let mut boxes = vec![UnitBox::new(0, TPoint3::new(0.0, 1.0, 2.0))];
    let ray = TRay3::new(TPoint3::new(0.0, 0.0, 0.0), TVector3::new(1.0, 0.0, 0.0));
    let bvh = TBvh3::build(&mut boxes);

    assert!(bvh.traverse(&ray, &boxes).is_empty());
    assert!(bvh.traverse_iterator(&ray, &boxes).next().is_none());
    assert!(bvh.nearest_traverse_iterator(&ray, &boxes).next().is_none());
    assert!(bvh.flatten().traverse(&ray, &boxes).is_empty())
}

/// Make sure the root node can be returned when it is intersected.
#[test]
fn test_traverse_one_node_bvh_intersection() {
    let mut boxes = vec![UnitBox::new(0, TPoint3::new(10.0, 0.0, 0.0))];
    let ray = TRay3::new(TPoint3::new(0.0, 0.0, 0.0), TVector3::new(1.0, 0.0, 0.0));
    let bvh = TBvh3::build(&mut boxes);

    assert_eq!(bvh.traverse(&ray, &boxes).len(), 1);
    assert_eq!(bvh.traverse_iterator(&ray, &boxes).count(), 1);
    assert_eq!(bvh.nearest_traverse_iterator(&ray, &boxes).count(), 1);
    assert_eq!(bvh.flatten().traverse(&ray, &boxes).len(), 1)
}

/// Two-shape BVHs take the dedicated binary-leaf fast path and must remain consistent, tight,
/// and update both shapes' `bh_node_index`.
#[test]
fn test_build_two_shape_bvh() {
    use bvh::bounding_hierarchy::BHShape;

    for positions in [
        [TPoint3::new(-5.0, 0.0, 0.0), TPoint3::new(5.0, 0.0, 0.0)],
        [TPoint3::new(5.0, 0.0, 0.0), TPoint3::new(-5.0, 0.0, 0.0)],
        [TPoint3::new(0.0, 0.0, 0.0), TPoint3::new(0.0, 0.0, 0.0)],
    ] {
        let mut boxes = vec![UnitBox::new(0, positions[0]), UnitBox::new(1, positions[1])];
        let bvh = TBvh3::build(&mut boxes);
        assert_eq!(bvh.nodes.len(), 3);
        bvh.assert_consistent(&boxes);
        bvh.assert_tight();
        assert_ne!(boxes[0].bh_node_index(), boxes[1].bh_node_index());
        assert_eq!(bvh.nodes[boxes[0].bh_node_index()].shape_index(), Some(0));
        assert_eq!(bvh.nodes[boxes[1].bh_node_index()].shape_index(), Some(1));

        let ray = TRay3::new(TPoint3::new(-10.0, 0.0, 0.0), TVector3::new(1.0, 0.0, 0.0));
        let hits = bvh.traverse(&ray, &boxes);
        assert_eq!(hits.len(), 2);
    }
}

/// Shapes with coincident centroids (`split_axis_size < EPSILON`) or overflowing centroid spans
/// (`split_axis_size == INFINITY`) must still build a consistent, tight BVH without panicking.
#[test]
fn test_build_degenerate_and_overflowing_spans() {
    // Coincident centroids across 8 shapes.
    let mut coincident: Vec<UnitBox> = (0..8)
        .map(|i| UnitBox::new(i, TPoint3::new(1.0, 2.0, 3.0)))
        .collect();
    let bvh = TBvh3::build(&mut coincident);
    assert_eq!(bvh.nodes.len(), 15);
    bvh.assert_consistent(&coincident);
    bvh.assert_tight();

    // Centroid span overflows `f32::MAX` (`3e38 - (-3e38) == inf`).
    let mut wide_span = vec![
        UnitBox::new(0, TPoint3::new(-3.0e38, 0.0, 0.0)),
        UnitBox::new(1, TPoint3::new(0.0, 0.0, 0.0)),
        UnitBox::new(2, TPoint3::new(3.0e38, 0.0, 0.0)),
        UnitBox::new(3, TPoint3::new(1.0, 1.0, 0.0)),
    ];
    let bvh_wide = TBvh3::build(&mut wide_span);
    assert_eq!(bvh_wide.nodes.len(), 7);
    bvh_wide.assert_consistent(&wide_span);
    bvh_wide.assert_tight();
}

/// Verify `Bvh::build` across `f64` and multiple dimensions (2D, 3D, 4D).
#[test]
fn test_build_f64_multi_dim() {
    use bvh::{
        aabb::{Aabb, Bounded},
        bounding_hierarchy::BHShape,
        bvh::Bvh,
    };
    use nalgebra::{Point, SVector};

    struct BoxNd<const D: usize> {
        aabb: Aabb<f64, D>,
        node_index: usize,
    }
    impl<const D: usize> Bounded<f64, D> for BoxNd<D> {
        fn aabb(&self) -> Aabb<f64, D> {
            self.aabb
        }
    }
    impl<const D: usize> BHShape<f64, D> for BoxNd<D> {
        fn set_bh_node_index(&mut self, index: usize) {
            self.node_index = index;
        }
        fn bh_node_index(&self) -> usize {
            self.node_index
        }
    }

    fn check<const D: usize>() {
        let mut shapes: Vec<BoxNd<D>> = (0..32)
            .map(|i| {
                let f = i as f64;
                let min = Point::from(SVector::from_fn(|axis, _| f * (axis as f64 + 1.0)));
                let max = Point::from(SVector::from_fn(|axis, _| f * (axis as f64 + 1.0) + 0.5));
                BoxNd {
                    aabb: Aabb::with_bounds(min, max),
                    node_index: 0,
                }
            })
            .collect();
        let bvh = Bvh::<f64, D>::build(&mut shapes);
        assert_eq!(bvh.nodes.len(), 63);
        bvh.assert_consistent(&shapes);
        bvh.assert_tight();
    }

    check::<2>();
    check::<3>();
    check::<4>();
}

/// Ensure the highest bucket (`NUM_BUCKETS - 1`) is populated and evaluated as a distinct SAH
/// split plane rather than being merged into the preceding bucket.
#[test]
fn test_build_sah_separates_top_bucket() {
    // 1 box at x=0 (bucket 0), 1 box at x=67 (bucket 4), and 100 boxes at x=100 (bucket 5).
    // Separating bucket 5 from buckets 0..=4 has ~12x lower SAH cost than separating bucket 0.
    let mut boxes = vec![
        UnitBox::new(0, TPoint3::new(0.0, 0.0, 0.0)),
        UnitBox::new(1, TPoint3::new(67.0, 0.0, 0.0)),
    ];
    for i in 0..100 {
        boxes.push(UnitBox::new(2 + i, TPoint3::new(100.0, 0.0, 0.0)));
    }
    let bvh = TBvh3::build(&mut boxes);
    bvh.assert_consistent(&boxes);
    bvh.assert_tight();

    // The root must isolate the 100 boxes at x=100 in the right child (min.x == 99.5).
    let root = bvh.nodes[0];
    assert!(
        (root.child_r_aabb().min.x - 99.5).abs() < 1e-4,
        "expected root right child to contain only the x=100 cluster, got {:?}",
        root.child_r_aabb()
    );
}
