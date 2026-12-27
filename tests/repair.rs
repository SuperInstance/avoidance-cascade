use avoidance_cascade::{BalancedLearner, CascadeDetector, ExplorationScheduler};

#[test]
fn every_agent_is_explored_in_turn() {
    for n in [1usize, 7, 100] {
        let mut s = ExplorationScheduler::new(0.9);
        for _ in 0..200 {
            s.advance();
        }
        let mut seen = vec![false; n];
        for _ in 0..n {
            let explorers = s.forced_explorers(n);
            // should_explore and forced_explorers must agree.
            let want: Vec<usize> = (0..n).filter(|&i| s.should_explore(i, n)).collect();
            let mut got = explorers.clone();
            got.sort_unstable();
            assert_eq!(got, want);
            explorers.iter().for_each(|&i| seen[i] = true);
            s.advance();
        }
        assert!(seen.iter().all(|&x| x), "{n}");
    }
}

#[test]
fn penalties_count_for_an_untried_option() {
    let mut l = BalancedLearner::new(0.1, 0.0).with_options(2);
    for _ in 0..5 {
        l.record_negative(0, 1.0);
    }
    assert_eq!(format!("{:?}", l.decide(0)), "Avoid");
    assert_eq!(format!("{:?}", l.decide(1)), "Explore");
}

#[test]
fn numbers_that_are_not_finite_are_ignored() {
    let mut l = BalancedLearner::new(0.1, 0.0).with_options(1);
    l.record_reward(0, 1.0);
    l.record_reward(0, f64::NAN);
    l.record_negative(0, f64::NAN);
    l.record_negative(0, -5.0);
    assert_eq!((l.avg_reward(0), l.avoid_weight(0)), (1.0, 0.0));
}

#[test]
fn an_empty_round_does_not_end_a_cascade() {
    let mut d = CascadeDetector::new(0.9);
    assert!(d.check(10, 10));
    assert!(!d.check(0, 0));
    assert!(d.is_cascade_active());
    assert_eq!((d.total_recoveries(), d.ratio_history().len()), (0, 1));
}
