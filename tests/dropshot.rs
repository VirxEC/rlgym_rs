#![cfg(feature = "dropshot")]
//! The `dropshot` feature adds the tile damage grid to `GameState`.
//!
//! The grid is `Some` only in Dropshot mode. It reflects the live arena
//! state on every snapshot.

use rlgym::{
    Action, Env, FullObs, GameState, Obs, Reward, SharedInfoProvider, StateSetter, Terminal,
    Truncate,
    rocketsim::{Arena, CarBodyConfig, CarControls, GameMode, Team, TileDamageState, init},
};

#[derive(Default)]
struct DummySharedInfo;

impl SharedInfoProvider for DummySharedInfo {
    fn reset(&mut self, _initial_state: &GameState) {}

    fn update(&mut self, _game_state: &GameState) {}
}

struct Kickoff;

impl StateSetter<DummySharedInfo> for Kickoff {
    fn apply(&mut self, arena: &mut Arena, _shared_info: &mut DummySharedInfo) {
        arena.reset_to_random_kickoff(Some(1));
    }
}

struct DummyObs;

impl Obs<DummySharedInfo> for DummyObs {
    fn get_obs_space(&self, _shared_info: &DummySharedInfo) -> usize {
        0
    }

    fn reset(&mut self, _initial_state: &GameState, _shared_info: &mut DummySharedInfo) {}

    fn build_obs(&mut self, state: &GameState, _shared_info: &mut DummySharedInfo) -> FullObs {
        vec![Vec::new(); state.cars.len()]
    }
}

#[derive(Default)]
struct DummyAction {
    parsed: Vec<(usize, CarControls)>,
}

impl Action<DummySharedInfo> for DummyAction {
    type Input = ();

    fn get_tick_skip() -> u8 {
        1
    }

    fn get_action_space(&self, _shared_info: &DummySharedInfo) -> usize {
        1
    }

    fn reset(&mut self, _initial_state: &GameState, _shared_info: &mut DummySharedInfo) {}

    fn parse_actions<'a>(
        &'a mut self,
        _actions: &[Self::Input],
        _state: &GameState,
        _shared_info: &'a mut DummySharedInfo,
    ) -> &'a [(usize, CarControls)] {
        &self.parsed
    }

    fn get_action_masks(
        &mut self,
        state: &GameState,
        _shared_info: &mut DummySharedInfo,
    ) -> Vec<Vec<bool>> {
        vec![vec![true]; state.cars.len()]
    }
}

struct DummyReward;

impl Reward<DummySharedInfo> for DummyReward {
    fn reset(&mut self, _initial_state: &GameState, _shared_info: &mut DummySharedInfo) {}

    fn get_rewards(&mut self, state: &GameState, _shared_info: &mut DummySharedInfo) -> Vec<f32> {
        vec![0.0; state.cars.len()]
    }
}

struct DummyTerminal;

impl Terminal<DummySharedInfo> for DummyTerminal {
    fn reset(&mut self, _initial_state: &GameState, _shared_info: &mut DummySharedInfo) {}

    fn is_terminal(&mut self, _state: &GameState, _shared_info: &mut DummySharedInfo) -> bool {
        false
    }
}

struct DummyTruncate;

impl Truncate<DummySharedInfo> for DummyTruncate {
    fn reset(&mut self, _initial_state: &GameState, _shared_info: &mut DummySharedInfo) {}

    fn should_truncate(&mut self, _state: &GameState, _shared_info: &mut DummySharedInfo) -> bool {
        false
    }
}

type TestEnv =
    Env<Kickoff, DummyObs, DummyAction, DummyReward, DummyTerminal, DummyTruncate, DummySharedInfo>;

fn make_env(game_mode: GameMode) -> TestEnv {
    init("collision_meshes", true).unwrap();
    let mut arena = Arena::new(game_mode);
    arena.add_car(Team::Blue, CarBodyConfig::OCTANE);
    arena.add_car(Team::Orange, CarBodyConfig::OCTANE);
    Env::new(
        arena,
        Kickoff,
        DummyObs,
        DummyAction::default(),
        DummyReward,
        DummyTerminal,
        DummyTruncate,
        DummySharedInfo,
    )
}

#[test]
fn dropshot_state_carries_tile_grid() {
    let mut env = make_env(GameMode::Dropshot);
    let (state, _, _) = env.reset();
    assert_eq!(state.game_mode, GameMode::Dropshot);
    assert!(state.boost_pads.is_empty());

    let tiles = state.tile_states.expect("Dropshot state carries tiles");
    assert_eq!(tiles.states[0].len(), 70);
    assert_eq!(tiles.states[1].len(), 70);
    assert!(
        tiles
            .states
            .iter()
            .flatten()
            .all(|t| *t == TileDamageState::Full)
    );

    // Later snapshots reflect live arena damage.
    env.arena
        .edit_tile_states(|tiles| tiles.states[1][6] = TileDamageState::Broken);
    let state = env.current_state();
    let tiles = state.tile_states.expect("Dropshot state carries tiles");
    assert_eq!(tiles.states[1][6], TileDamageState::Broken);
    assert_eq!(tiles.states[0][6], TileDamageState::Full);
}

#[test]
fn soccar_state_has_no_tile_grid() {
    let mut env = make_env(GameMode::Soccar);
    let (state, _, _) = env.reset();
    assert_eq!(state.game_mode, GameMode::Soccar);
    assert_eq!(state.tile_states, None);
    assert_eq!(state.boost_pads.len(), 34);
}
