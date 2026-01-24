// Stream Q (Discrete) example for ESP32 (Arduino / PlatformIO)
#include <Arduino.h>
#define AG_EMBEDDED 1
#include "matrix.h"
#include "autograd.h"
#include "layers.h"
#include "stream_q.h"
#include "cartpole.h"

// Include ESP32-S3 DSP optimizations if available
#if AG_ESP32_DSP
#include "esp32_dsp.h"
#endif

static const int HIDDEN = 32; // balance performance/memory
static int g_step = 0;
static int g_episode = 1;
static CartPoleEnvDiscrete env;
static StreamQ agent(4, 2, 1.0f, 0.99f, 0.8f, 2.0f);
static nn::Sequential qnet;
static ag::Matrix state;
static float episodic_return = 0.0f;

void setup() {
	Serial.begin(115200);
	while (!Serial) { delay(10); }
	Serial.printf("Booting StreamQ (Arduino / PlatformIO)\n");	
	ag::manual_seed(123);

	// Q-network: (4 -> H -> H -> 2)
	qnet.add(nn::Linear(4, HIDDEN, 0.9f));
	qnet.add(nn::LayerNorm());
	qnet.add(nn::LeakyReLU());
	qnet.add(nn::Linear(HIDDEN, HIDDEN, 0.9f));
	qnet.add(nn::LayerNorm());
	qnet.add(nn::LeakyReLU());
	qnet.add(nn::Linear(HIDDEN, 2, 0.9f));
	agent.set_model(qnet);

	state = env.reset();
	state = agent.normalize_observation(state);
}

void loop() {
	ag::Tensor s(state, false);
	auto [action, is_nongreedy] = agent.sample_action(s);
	auto [next_state, reward, terminated, truncated] = env.step(action);
	next_state = agent.normalize_observation(next_state);
	float scaled = agent.scale_reward(reward, terminated || truncated);
	ag::Tensor sn(next_state, false);
	agent.update(s, action, scaled, sn, terminated || truncated, is_nongreedy);

	state = next_state;
	episodic_return += reward;

	if (terminated || truncated) {
		Serial.printf("[Q] Episode: %d Return: %f Step: %d\n", g_episode, episodic_return, g_step);
		episodic_return = 0.0f;
		state = env.reset();
		state = agent.normalize_observation(state);
		++g_episode;
	} else {
		++g_step;
	}

	// Tiny delay to keep serial readable; remove to run faster
	delay(1);
}
