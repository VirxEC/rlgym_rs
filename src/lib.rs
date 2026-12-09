#[cfg(feature = "vis")]
use std::io;

pub use rocketsim;
#[cfg(feature = "dropshot")]
use rocketsim::TileStates;
use rocketsim::{
    Arena, ArenaEvent, ArenaStepBuffers, BallState, BoostPadConfig, BoostPadState, CarControls,
    CarInfo, CarState, GameMode, consts,
};
#[cfg(feature = "vis")]
use rocketsim_vis::ArenaVisExt;

pub type FullObs = Vec<Vec<f32>>;
pub type ActionMasks = Vec<Vec<bool>>;

/// What a pooled observation entity slot represents, for debug rendering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum EntityDebugKind {
    #[default]
    Teammate,
    Opponent,
    BigBoostPad,
    SmallBoostPad,
    /// A Dropshot floor tile (pooled entity slot in place of a boost pad).
    Tile,
}

/// World-space target for one pooled entity slot of one agent.
#[derive(Clone, Copy, Debug, Default)]
pub struct EntityDebugTarget {
    /// Stable arena index of the car or boost pad this slot refers to.
    pub entity_id: usize,
    pub position: [f32; 3],
    pub kind: EntityDebugKind,
}

#[derive(Debug, Clone)]
pub struct GameState {
    pub game_mode: GameMode,
    pub tick_count: u64,
    pub ball: BallState,
    pub cars: Vec<(CarInfo, CarState)>,
    pub boost_pads: Vec<(BoostPadConfig, BoostPadState)>,
    /// Dropshot tile damage grid. `Some` only in Dropshot mode. The field
    /// exists only with the `dropshot` feature.
    #[cfg(feature = "dropshot")]
    pub tile_states: Option<TileStates>,
    pub events: Vec<ArenaEvent>,
}

impl GameState {
    fn ball_within_hoops_goal_xy_margin_eq(x: f32, y: f32) -> f32 {
        const SCALE_Y: f32 = 0.9;
        const OFFSET_Y: f32 = 2770.0;
        const RADIUS_SQ: f32 = 716.0 * 716.0;

        let dy = y.abs() * SCALE_Y - OFFSET_Y;
        let dist_sq = x * x + dy * dy;
        dist_sq - RADIUS_SQ
    }

    pub fn is_ball_scored(&self) -> bool {
        match self.game_mode {
            GameMode::Soccar | GameMode::Heatseeker | GameMode::Snowday => {
                self.ball.pos.y.abs()
                    > consts::goal::SOCCAR_GOAL_SCORE_BASE_THRESHOLD_Y
                        + consts::ball::get_radius(self.game_mode)
            }
            GameMode::Hoops => {
                if self.ball.pos.z < consts::goal::HOOPS_GOAL_SCORE_THRESHOLD_Z {
                    Self::ball_within_hoops_goal_xy_margin_eq(self.ball.pos.x, self.ball.pos.y)
                        < 0.0
                } else {
                    false
                }
            }
            GameMode::Dropshot => {
                self.ball.pos.z < -consts::ball::get_radius(self.game_mode) * 1.75
            }
            GameMode::TheVoid => false,
        }
    }

    pub fn num_cars(&self) -> usize {
        self.cars.len()
    }

    pub fn num_boost_pads(&self) -> usize {
        self.boost_pads.len()
    }
}

pub struct StepResult {
    pub obs: FullObs,
    pub action_masks: ActionMasks,
    pub rewards: Vec<f32>,
    pub is_terminal: bool,
    pub truncated: bool,
    pub state: GameState,
}

pub struct Env<SS, OBS, ACT, REW, TERM, TRUNC, SI>
where
    SS: StateSetter<SI>,
    OBS: Obs<SI>,
    ACT: Action<SI>,
    REW: Reward<SI>,
    TERM: Terminal<SI>,
    TRUNC: Truncate<SI>,
{
    pub arena: Arena,
    pub state_setter: SS,
    pub observations: OBS,
    pub action: ACT,
    pub reward: REW,
    pub terminal: TERM,
    pub truncate: TRUNC,
    pub shared_info: SI,
    tick_skip: u8,
    action_delay: u8,
    events: Vec<ArenaEvent>,
}

impl<SS, OBS, ACT, REW, TERM, TRUNC, SI> Env<SS, OBS, ACT, REW, TERM, TRUNC, SI>
where
    SS: StateSetter<SI>,
    OBS: Obs<SI>,
    ACT: Action<SI>,
    REW: Reward<SI>,
    TERM: Terminal<SI>,
    TRUNC: Truncate<SI>,
    SI: SharedInfoProvider,
{
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        arena: Arena,
        state_setter: SS,
        observations: OBS,
        action: ACT,
        reward: REW,
        terminal: TERM,
        truncate: TRUNC,
        shared_info: SI,
    ) -> Self {
        Self {
            arena,
            state_setter,
            observations,
            action,
            reward,
            terminal,
            truncate,
            shared_info,
            tick_skip: ACT::get_tick_skip(),
            action_delay: ACT::get_action_delay(),
            events: Vec::new(),
        }
    }

    /// Attach or detach the rocketsim viewer.
    #[cfg(feature = "vis")]
    ///
    /// The viewer is for debugging and visualization. It can reduce
    /// environment performance.
    pub fn set_vis_enabled(&mut self, enabled: bool) -> io::Result<()> {
        self.arena.try_set_vis_enabled(enabled)
    }

    /// Attach to a viewer at a numeric socket address, or detach with `None`.
    #[cfg(feature = "vis")]
    ///
    /// Unlike [`Self::set_vis_enabled`], this does not start a viewer process.
    pub fn set_net_vis(&mut self, addr: Option<&str>) -> io::Result<()> {
        self.arena.try_set_net_vis(addr)
    }

    /// Return whether the viewer is connected to this arena.
    #[cfg(feature = "vis")]
    pub fn vis_connected(&self) -> bool {
        self.arena.vis_connected()
    }

    /// Return the latest viewer controls and action request, if available.
    #[cfg(feature = "vis")]
    pub fn latest_vis_controls(&self) -> Option<rocketsim_vis::proto::ControlMsg> {
        self.arena.latest_vis_controls()
    }

    /// Consume pending action requests from the viewer.
    #[cfg(feature = "vis")]
    ///
    /// Bit 0 requests reset, bit 1 requests a dribble, and bit 2 requests a
    /// ball launch. This method does not perform the requested action.
    pub fn take_vis_actions(&mut self) -> u8 {
        self.arena.take_vis_actions()
    }

    /// Return a retained-scene renderer when a viewer is attached.
    #[cfg(feature = "vis")]
    pub fn debug_renderer(&self) -> Option<rocketsim_vis::debug::DebugRenderer> {
        self.arena.debug_renderer()
    }

    pub fn get_obs_space(&self) -> usize {
        self.observations.get_obs_space(&self.shared_info)
    }

    pub fn get_action_space(&self) -> usize {
        self.action.get_action_space(&self.shared_info)
    }

    pub fn num_cars(&self) -> usize {
        self.arena.num_cars()
    }

    pub fn get_shared_info(&self) -> &SI {
        &self.shared_info
    }

    pub fn get_mut_shared_info(&mut self) -> &mut SI {
        &mut self.shared_info
    }

    fn get_game_state(&self) -> GameState {
        let cars = (0..self.arena.num_cars())
            .map(|i| {
                let (info, state) = self.arena.get_car_info_and_state(i);
                (*info, *state)
            })
            .collect::<Vec<_>>();
        let ball = *self.arena.get_ball_state();

        let boost_pads = match self.arena.game_mode() {
            GameMode::Soccar | GameMode::Hoops | GameMode::Snowday => {
                (0..self.arena.num_boost_pads())
                    .map(|i| {
                        (
                            *self.arena.get_boost_pad_config(i),
                            self.arena.get_boost_pad_state(i),
                        )
                    })
                    .collect()
            }
            GameMode::Dropshot | GameMode::Heatseeker | GameMode::TheVoid => Vec::new(),
        };

        #[cfg(feature = "dropshot")]
        let tile_states = match self.arena.game_mode() {
            GameMode::Dropshot => Some(*self.arena.get_tile_states()),
            _ => None,
        };

        GameState {
            game_mode: self.arena.game_mode(),
            tick_count: self.arena.tick_count(),
            cars,
            ball,
            boost_pads,
            #[cfg(feature = "dropshot")]
            tile_states,
            events: self.events.clone(),
        }
    }

    /// Snapshot the simulator's current state without updating environment
    /// components or producing observations.
    pub fn current_state(&self) -> GameState {
        self.get_game_state()
    }

    /// returns next obs
    pub fn reset(&mut self) -> (GameState, FullObs, Vec<Vec<bool>>) {
        self.events.clear();
        self.state_setter
            .apply(&mut self.arena, &mut self.shared_info);

        let state = self.get_game_state();
        self.shared_info.reset(&state);
        self.observations.reset(&state, &mut self.shared_info);
        self.action.reset(&state, &mut self.shared_info);
        self.terminal.reset(&state, &mut self.shared_info);
        self.truncate.reset(&state, &mut self.shared_info);
        self.reward.reset(&state, &mut self.shared_info);

        let obs = self.observations.build_obs(&state, &mut self.shared_info);
        let masks = self.action.get_action_masks(&state, &mut self.shared_info);
        debug_assert!(
            !obs.iter().any(|a| a.iter().copied().any(f32::is_nan)),
            "NaN in obs: {obs:?}"
        );

        (state, obs, masks)
    }

    /// Number of simulator ticks in one policy decision interval.
    ///
    /// When action delay is enabled, the previous action is held for
    /// [`Self::get_action_delay`] ticks and the newly selected action is held
    /// for the remaining ticks in this interval.
    pub fn get_tick_skip(&self) -> u8 {
        self.tick_skip
    }

    /// Number of simulator ticks for which the previous action is held after
    /// an observation is collected and before the newly selected action is applied.
    ///
    /// This models controller/inference latency (for example, RLBot's one-tick
    /// action delay). The collector is responsible for scheduling the split step.
    pub fn get_action_delay(&self) -> u8 {
        self.action_delay
    }

    pub fn pre_step(
        &mut self,
        initial_state: &GameState,
        raw_actions: &[<ACT as Action<SI>>::Input],
    ) {
        self.events.clear();
        self.apply_actions(initial_state, raw_actions);
    }

    /// Clear per-step events and apply neutral controls to every car.
    ///
    /// This is used for the initial delayed segment after an environment reset,
    /// before any policy action has been selected to hold.
    pub fn pre_step_neutral(&mut self, state: &GameState) {
        self.events.clear();
        self.apply_neutral_actions(state);
    }

    /// Apply neutral controls to every car without clearing events or
    /// finalizing a step.
    pub fn apply_neutral_actions(&mut self, state: &GameState) {
        for (info, _) in &state.cars {
            self.arena
                .set_car_controls(info.idx, CarControls::default());
        }
    }

    /// Parse and apply actions without clearing events or finalizing a step.
    ///
    /// This supports splitting a policy decision interval into multiple physics
    /// segments, such as holding the prior action during an action-delay window.
    pub fn apply_actions(&mut self, state: &GameState, raw_actions: &[<ACT as Action<SI>>::Input]) {
        let parsed_actions = self
            .action
            .parse_actions(raw_actions, state, &mut self.shared_info);

        for (car_idx, action) in parsed_actions.iter().copied() {
            self.arena.set_car_controls(car_idx, action);
        }
    }

    /// Advance the simulator without building observations or evaluating
    /// rewards, terminals, or truncation.
    ///
    /// [`SharedInfoProvider::on_tick`] is called once per tick so rewards
    /// (or other components) can accumulate per-tick data in `SharedInfo`
    /// at low cost, without building a [`GameState`] every tick.
    pub fn step_physics(&mut self, ticks: u8) {
        for _ in 0..ticks {
            self.arena.step_tick();
            self.after_tick();
        }
    }

    /// Advance the simulator using caller-owned step storage.
    ///
    /// This is [`Self::step_physics`] with [`ArenaStepBuffers`] exchanged for
    /// the arena's own temporary solver and contact storage on every tick.
    /// Reuse one buffer set for all the arenas a worker thread steps: the
    /// arenas then keep only their world state, and the scratch storage stays
    /// warm on the worker instead of growing once per arena.
    pub fn step_physics_with_buffers(&mut self, ticks: u8, buffers: &mut ArenaStepBuffers) {
        for _ in 0..ticks {
            self.arena.step_tick_with_buffers(buffers);
            self.after_tick();
        }
    }

    /// Per-tick bookkeeping shared by both stepping paths.
    fn after_tick(&mut self) {
        let arena = &self.arena;
        let tick_events = arena.get_last_step_events();
        self.shared_info.on_tick(arena, tick_events);
        self.events.extend_from_slice(tick_events);
    }

    /// Advance the simulator by a single tick.
    ///
    /// Convenience wrapper around [`Self::step_physics`] for manual stepping
    /// (e.g. render loops). Prefer this over `env.arena.step_tick()`, which
    /// bypasses [`SharedInfoProvider::on_tick`] and per-step event tracking.
    pub fn step_tick(&mut self) {
        self.step_physics(1);
    }

    pub fn post_step(&mut self) -> StepResult {
        let state = self.get_game_state();

        self.shared_info.update(&state);
        let obs = self.observations.build_obs(&state, &mut self.shared_info);
        let action_masks = self.action.get_action_masks(&state, &mut self.shared_info);
        let rewards = self.reward.get_rewards(&state, &mut self.shared_info);
        let is_terminal = self.terminal.is_terminal(&state, &mut self.shared_info);
        let truncated = self.truncate.should_truncate(&state, &mut self.shared_info);

        debug_assert!(
            !obs.iter().any(|a| a.iter().copied().any(f32::is_nan)),
            "NaN in obs: {obs:?}"
        );
        debug_assert!(
            !rewards.iter().copied().any(f32::is_nan),
            "NaN in rewards: {rewards:?}"
        );

        StepResult {
            obs,
            action_masks,
            rewards,
            is_terminal,
            truncated,
            state,
        }
    }

    pub fn step(&mut self, initial_state: &GameState, raw_actions: &[ACT::Input]) -> StepResult {
        self.pre_step(initial_state, raw_actions);
        self.step_physics(self.tick_skip);
        self.post_step()
    }
}

pub trait SharedInfoProvider {
    fn reset(&mut self, initial_state: &GameState);
    fn update(&mut self, game_state: &GameState);

    /// Called once per simulator tick inside [`Env::step_physics`].
    fn on_tick(&mut self, arena: &Arena, tick_events: &[ArenaEvent]) {
        let _ = (arena, tick_events);
    }

    /// Publish entity slots for pooled-observation debug rendering.
    ///
    /// The outer vector follows observation order (one entry per car); the
    /// inner vector follows the model's entity order: peers first, then boost
    /// pads. `None` marks a padded peer slot.
    fn set_entity_debug_targets(&mut self, _targets: Vec<Vec<Option<EntityDebugTarget>>>) {}

    /// Entity slots published by the observation builder, if any.
    fn entity_debug_targets(&self) -> &[Vec<Option<EntityDebugTarget>>] {
        &[]
    }
}

pub trait StateSetter<SI> {
    fn apply(&mut self, arena: &mut Arena, shared_info: &mut SI);
}

pub trait Obs<SI> {
    fn get_obs_space(&self, shared_info: &SI) -> usize;
    fn reset(&mut self, initial_state: &GameState, shared_info: &mut SI);
    fn build_obs(&mut self, state: &GameState, shared_info: &mut SI) -> FullObs;
}

pub trait Action<SI> {
    type Input;

    /// Number of simulator ticks in one policy decision interval.
    ///
    /// With a non-zero [`Self::get_action_delay`], the previous action is held
    /// for the delay and the newly selected action is held for the remaining
    /// ticks.
    fn get_tick_skip() -> u8;

    /// Number of ticks to hold the previous action before applying a newly
    /// selected action. Defaults to zero for backwards compatibility.
    fn get_action_delay() -> u8 {
        0
    }

    fn get_action_space(&self, shared_info: &SI) -> usize;
    fn reset(&mut self, initial_state: &GameState, shared_info: &mut SI);
    fn parse_actions<'a>(
        &'a mut self,
        actions: &[Self::Input],
        state: &GameState,
        shared_info: &'a mut SI,
    ) -> &'a [(usize, CarControls)];
    fn get_action_masks(&mut self, state: &GameState, shared_info: &mut SI) -> Vec<Vec<bool>>;
}

pub trait Reward<SI> {
    fn reset(&mut self, initial_state: &GameState, shared_info: &mut SI);
    fn get_rewards(&mut self, state: &GameState, shared_info: &mut SI) -> Vec<f32>;
}

pub trait Terminal<SI> {
    fn reset(&mut self, initial_state: &GameState, shared_info: &mut SI);
    fn is_terminal(&mut self, state: &GameState, shared_info: &mut SI) -> bool;
}

pub trait Truncate<SI> {
    fn reset(&mut self, initial_state: &GameState, shared_info: &mut SI);
    fn should_truncate(&mut self, state: &GameState, shared_info: &mut SI) -> bool;
}
