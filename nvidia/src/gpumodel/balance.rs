//! Placement preference for new adaptive replacements on a main/auxiliary pair.
//! Scores approximate demand. Leave the main GPU headroom for attention and shared experts.
const MAIN_TO_AUX: f32 = 0.65;
const MAX_EXTRA_COST: f32 = 0.20;

pub(super) fn enabled(arena: bool, adapt: usize, main: bool, single_aux: bool) -> bool {
    arena && adapt > 0 && main && single_aux
}

// The caller only offers same-type victims with a free staging slot. Prefer the
// lighter store only when its victim is cold enough and close to the global minimum.
pub(super) fn choose(
    demand: [f32; 2],
    incoming: f32,
    best: (f32, usize),
    victim: impl FnOnce(usize) -> Option<f32>,
) -> (f32, usize) {
    let preferred = usize::from(demand[0] > MAIN_TO_AUX * demand[1]);
    if preferred != best.1 {
        if let Some(cost) = victim(preferred) {
            if cost < incoming * 0.5 && cost <= best.0 + MAX_EXTRA_COST * incoming {
                return (cost, preferred);
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_arena_and_two_adaptive_stores() {
        assert!(enabled(true, 8, true, true));
        assert!(!enabled(false, 8, true, true));
        assert!(!enabled(true, 0, true, true));
        assert!(!enabled(true, 8, false, true));
        assert!(!enabled(true, 8, true, false));
    }

    #[test]
    fn favors_either_store_with_main_headroom() {
        assert_eq!(choose([7., 10.], 10., (1., 0), |_| Some(3.)), (3., 1));
        assert_eq!(choose([6., 10.], 10., (1., 1), |_| Some(2.)), (2., 0));
        assert_eq!(choose([0., 0.], 10., (1., 0), |_| unreachable!()), (1., 0));
    }

    #[test]
    fn respects_capacity_cost_and_hysteresis() {
        let demand = [9., 1.];
        assert_eq!(choose(demand, 10., (1., 0), |_| None), (1., 0));
        assert_eq!(choose(demand, 10., (1., 0), |_| Some(3.1)), (1., 0));
        assert_eq!(choose(demand, 10., (4., 0), |_| Some(5.)), (4., 0));
    }
}
