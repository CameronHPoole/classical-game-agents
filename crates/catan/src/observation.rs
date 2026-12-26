//! Imperfect-information observation boundary and hidden-state determinization
//! for fair ISMCTS play (agents never peek at opponent hands or deck order).

use sim::rng::SplitMix64;

use crate::state::{
    CatanState, DevCard, Resource, BANK_SUPPLY, MAX_PLAYERS, NUM_DEV_TYPES, NUM_RESOURCES,
};

/// Information legally visible to `viewer` (hides opponent hand compositions and deck order).
#[derive(Debug, Clone)]
pub struct PlayerObservation {
    pub viewer: u8,
    pub state_public: CatanState,
    pub opp_hand_counts: [u8; MAX_PLAYERS],
    pub opp_dev_counts: [u8; MAX_PLAYERS],
}

impl PlayerObservation {
    pub fn from_state(state: &CatanState, viewer: usize) -> Self {
        let mut pub_state = *state;
        let mut opp_hand_counts = [0u8; MAX_PLAYERS];
        let mut opp_dev_counts = [0u8; MAX_PLAYERS];

        for p in 0..state.num_players as usize {
            opp_hand_counts[p] = state.hand_total(p);
            opp_dev_counts[p] = state.total_dev_cards(p);
            if p != viewer {
                // Scrub hidden opponent hands and unplayed dev cards from the public snapshot.
                pub_state.hands[p] = [0; NUM_RESOURCES];
                pub_state.dev_cards[p] = [0; NUM_DEV_TYPES];
            }
        }
        // Scrub face-down deck order.
        pub_state.dev_deck = [DevCard::Knight; 25];

        Self {
            viewer: viewer as u8,
            state_public: pub_state,
            opp_hand_counts,
            opp_dev_counts,
        }
    }

    /// Sample a consistent complete [`CatanState`] from the unknown resource and dev-card pools
    /// matching all public counts (bank supply, viewer's exact hand, opponents' card counts).
    pub fn determinize(&self, rng: &mut SplitMix64) -> CatanState {
        let mut s = self.state_public;
        let viewer = self.viewer as usize;
        let n = s.num_players as usize;

        // 1. Reconstruct hidden resource pool = BANK_SUPPLY - bank - viewer_hand per resource.
        let mut res_pool: Vec<Resource> = Vec::with_capacity(64);
        for r in Resource::ALL {
            let ri = r.index();
            let missing = BANK_SUPPLY
                .saturating_sub(s.bank[ri])
                .saturating_sub(s.hands[viewer][ri]);
            for _ in 0..missing {
                res_pool.push(r);
            }
        }
        rng.shuffle(&mut res_pool);

        let mut cursor = 0usize;
        for p in 0..n {
            if p == viewer {
                continue;
            }
            let need = self.opp_hand_counts[p] as usize;
            for _ in 0..need {
                if cursor < res_pool.len() {
                    s.hands[p][res_pool[cursor].index()] += 1;
                    cursor += 1;
                }
            }
        }

        // 2. Reconstruct hidden dev-card pool (deck + opponents' unplayed dev cards).
        // Initial 25-card distribution: [14 Knight, 5 VP, 2 RB, 2 YoP, 2 Mono].
        let initial_devs: [u8; NUM_DEV_TYPES] = [14, 5, 2, 2, 2];
        let played_knights_total: u8 = s.played_knights[..n].iter().sum();
        let mut dev_pool: Vec<DevCard> = Vec::with_capacity(25);
        for d in DevCard::ALL {
            let di = d.index();
            let used = s.dev_cards[viewer][di]
                + if d == DevCard::Knight {
                    played_knights_total
                } else {
                    0
                };
            let rem = initial_devs[di].saturating_sub(used);
            for _ in 0..rem {
                dev_pool.push(d);
            }
        }
        rng.shuffle(&mut dev_pool);

        let mut dc = 0usize;
        for p in 0..n {
            if p == viewer {
                continue;
            }
            for _ in 0..self.opp_dev_counts[p] {
                if dc < dev_pool.len() {
                    s.dev_cards[p][dev_pool[dc].index()] += 1;
                    dc += 1;
                }
            }
        }
        for i in 0..s.dev_deck_len as usize {
            if dc < dev_pool.len() {
                s.dev_deck[i] = dev_pool[dc];
                dc += 1;
            }
        }

        s.rng = SplitMix64::new(rng.next_u64());
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn determinization_preserves_viewer_hand_and_card_conservation() {
        let mut state = CatanState::new(4, 77);
        state.hands[0] = [2, 1, 0, 1, 0];
        state.hands[1] = [0, 2, 1, 0, 2];
        state.hands[2] = [1, 0, 2, 1, 0];
        state.hands[3] = [0, 0, 1, 2, 1];
        for r in 0..NUM_RESOURCES {
            let held: u8 = (0..4).map(|p| state.hands[p][r]).sum();
            state.bank[r] = BANK_SUPPLY - held;
        }

        let obs = PlayerObservation::from_state(&state, 0);
        assert_eq!(obs.state_public.hands[1], [0; 5]);

        let mut rng = SplitMix64::new(42);
        let det = obs.determinize(&mut rng);
        assert_eq!(det.hands[0], state.hands[0]);
        for p in 0..4 {
            assert_eq!(det.hand_total(p), state.hand_total(p));
        }
        for r in 0..NUM_RESOURCES {
            let total: u8 = det.bank[r] + (0..4).map(|p| det.hands[p][r]).sum::<u8>();
            assert_eq!(total, BANK_SUPPLY, "resource conservation violated for {r}");
        }
    }
}
