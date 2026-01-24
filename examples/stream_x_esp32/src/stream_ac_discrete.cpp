// Stream AC (Discrete) example for ESP32 (Arduino / PlatformIO)
#include <Arduino.h>
#define AG_EMBEDDED 1
#include "matrix.h"
#include "autograd.h"
#include "layers.h"
#include "stream_ac_discrete.h"
#include "cartpole.h"

#if AG_ESP32_DSP
#include "esp32_dsp.h"
#endif

static const int HIDDEN = 32;
static const int STATE_DIM = 4;
static const int ACTION_DIM = 2;
static int g_step = 0;
static int g_episode = 1;
static CartPoleEnvDiscrete env;
static DiscreteStreamAC agent(STATE_DIM, ACTION_DIM, 1.0f, 0.99f, 0.8f, 3.0f, 2.0f);
static nn::Sequential actor, critic;
static ag::Matrix state;
static float episodic_return = 0.0f;

void setup() {
	Serial.begin(115200);
	while (!Serial) { delay(10); }
	Serial.printf("Booting StreamAC Discrete (Arduino / PlatformIO)\n");
	ag::manual_seed(123);

	// Actor: (4 -> H -> H -> 2) + Softmax
	actor.add(nn::Linear(STATE_DIM, HIDDEN, 0.9f));
	actor.add(nn::LayerNorm());
	actor.add(nn::LeakyReLU());
	actor.add(nn::Linear(HIDDEN, HIDDEN, 0.9f));
	actor.add(nn::LayerNorm());
	actor.add(nn::LeakyReLU());
	actor.add(nn::Linear(HIDDEN, ACTION_DIM, 0.9f));
	actor.add(nn::Softmax());

	// Critic: (4 -> H -> H -> 1)
	critic.add(nn::Linear(STATE_DIM, HIDDEN, 0.9f));
	critic.add(nn::LayerNorm());
	critic.add(nn::LeakyReLU());
	critic.add(nn::Linear(HIDDEN, HIDDEN, 0.9f));
	critic.add(nn::LayerNorm());
	critic.add(nn::LeakyReLU());
	critic.add(nn::Linear(HIDDEN, 1, 0.9f));
	agent.set_model(actor, critic);
	state = env.reset();
	state = agent.normalize_observation(state);
}

void loop() {
	ag::Tensor s(state, false);
	ag::Tensor action_idx = agent.sample_action(s);
	int a = static_cast<int>(action_idx.item());
	auto [next_state, reward, terminated, truncated] = env.step(a);
	next_state = agent.normalize_observation(next_state);
	float scaled = agent.scale_reward(reward, terminated || truncated);
	ag::Tensor r(ag::Matrix::Constant(1, 1, scaled), false);
	ag::Tensor sn(next_state, false);
	agent.update(s, action_idx, r, sn, terminated || truncated);

	state = next_state;
	episodic_return += reward;

	if (terminated || truncated) {
		Serial.printf("[AC-Disc] Episode: %d Return: %f Step: %d\n", g_episode, episodic_return, g_step);
		episodic_return = 0.0f;
		state = env.reset();
		state = agent.normalize_observation(state);
		++g_episode;
	} else {
		++g_step;
	}

	delay(1);
}
