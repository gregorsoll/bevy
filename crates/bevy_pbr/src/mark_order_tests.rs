//! Tests of the mark order switch and the check counts.

use super::*;

#[test]
fn parse_order() {
    assert_eq!(MarkOrder::parse(None), MarkOrder::On);
    assert_eq!(MarkOrder::parse(Some("1")), MarkOrder::On);
    assert_eq!(MarkOrder::parse(Some("0")), MarkOrder::Off);
    assert_eq!(MarkOrder::parse(Some(" off ")), MarkOrder::Off);
    assert_eq!(MarkOrder::parse(Some("false")), MarkOrder::Off);
    assert_eq!(MarkOrder::parse(Some("check")), MarkOrder::Check);
}

fn at(key: u64, position: Option<u32>) -> Option<Placement> {
    Some(Placement { key, position })
}

#[test]
fn record_counts_pairs() {
    let mut counts = CheckCounts::default();
    record(&mut counts, at(1, Some(0)), at(1, Some(0)));
    record(&mut counts, at(1, None), at(1, None));
    record(&mut counts, at(1, Some(0)), at(2, Some(0)));
    record(&mut counts, at(1, Some(0)), at(1, Some(3)));
    record(&mut counts, at(1, Some(0)), None);
    record(&mut counts, None, at(3, Some(1)));
    record(&mut counts, None, None);
    assert_eq!(counts.compared, 4);
    assert_eq!(counts.unchanged, 2);
    assert_eq!(counts.mismatches, 1);
    assert_eq!(counts.reordered, 1);
    assert_eq!(counts.gone, 1);
    assert_eq!(counts.new, 1);
}

#[test]
fn key_change_is_not_reorder() {
    let mut counts = CheckCounts::default();
    record(&mut counts, at(1, Some(0)), at(2, Some(5)));
    assert_eq!(counts.mismatches, 1);
    assert_eq!(counts.reordered, 0);
}
