// Stream AC (Continuous) example for ESP32 (Arduino / PlatformIO)
#include <Arduino.h>
#define AG_EMBEDDED 1
#include "matrix.h"
#include "autograd.h"
#include "layers.h"
#include "stream_ac_continuous.h"
#include "cartpole.h"

#if AG_ESP32_DSP
#include "esp32_dsp.h"
#endif

static const int HIDDEN = 32;
static const int STATE_DIM = 4;
static const int ACTION_DIM = 1;
static int g_step = 0;
static int g_episode = 1;
static CartPoleEnvContinuous env;
static ContinuousStreamAC agent(STATE_DIM, 1.0f, 0.99f, 0.8f, 3.0f, 2.0f);
static nn::Sequential actor_backbone, mu_head, std_head, critic;
static ag::Matrix state;
static float episodic_return = 0.0f;

void setup() {
	Serial.begin(115200);
	while (!Serial) { delay(10); }
	Serial.printf("Booting StreamAC Continuous (Arduino / PlatformIO)\n");
	ag::manual_seed(123);

	// Actor backbone: (4 -> H -> H)
	actor_backbone.add(nn::Linear(STATE_DIM, HIDDEN, 0.9f));
	actor_backbone.add(nn::LayerNorm());
	actor_backbone.add(nn::LeakyReLU());
	actor_backbone.add(nn::Linear(HIDDEN, HIDDEN, 0.9f));
	actor_backbone.add(nn::LayerNorm());
	actor_backbone.add(nn::LeakyReLU());

	// Actor output heads (mu and std)
	mu_head.add(nn::Linear(HIDDEN, ACTION_DIM, 0.9f));
	std_head.add(nn::Linear(HIDDEN, ACTION_DIM, 0.9f));
	std_head.add(nn::Softplus());

	// Critic: (4 -> H -> H -> 1)
	critic.add(nn::Linear(STATE_DIM, HIDDEN, 0.9f));
	critic.add(nn::LayerNorm());
	critic.add(nn::LeakyReLU());
	critic.add(nn::Linear(HIDDEN, HIDDEN, 0.9f));
	critic.add(nn::LayerNorm());
	critic.add(nn::LeakyReLU());
	critic.add(nn::Linear(HIDDEN, 1, 0.9f));
	agent.set_model(actor_backbone, mu_head, std_head, critic);
	state = env.reset();
	state = agent.normalize_observation(state);
}

void loop() {
	ag::Tensor s(state, false);
	ag::Tensor action = agent.sample_action(s);
	auto [next_state, reward, terminated, truncated] = env.step(action.item());
	next_state = agent.normalize_observation(next_state);
	float scaled = agent.scale_reward(reward, terminated || truncated);
	ag::Tensor r(ag::Matrix::Constant(1, 1, scaled), false);
	ag::Tensor sn(next_state, false);
	agent.update(s, action, r, sn, terminated || truncated);

	state = next_state;
	episodic_return += reward;

	if (terminated || truncated) {
		Serial.printf("[AC-Cont] Episode: %d Return: %f Step: %d\n", g_episode, episodic_return, g_step);
		episodic_return = 0.0f;
		state = env.reset();
		state = agent.normalize_observation(state);
		++g_episode;
	} else {
		++g_step;
	}

	delay(1);
}
