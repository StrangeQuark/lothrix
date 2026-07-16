import cv2
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torch.multiprocessing as mp
import torch.distributions as distributions
from torch.distributions import Categorical

import gymnasium as gym
from gymnasium import ObservationWrapper
from gymnasium.spaces import Box

class Network(nn.Module):
    def __init__(self, action_size): # No longer takes state_size because the state is an image now
        # Call the super class and inherit the Network class
        super(Network, self).__init__()

        # Start with convolution, there are the "eyes" - Let's see the image before we go to FC layers
        # Args: 4 (input channels [4 greyscale frames]), 32 (output channels), 8 (kernel size - 8x8 kernel), 4(stride)
        self.conv1 = torch.nn.Conv2d(in_channels = 4, out_channels = 32, kernel_size = (3,3), stride = 2)
        self.conv2 = torch.nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size = (3,3), stride = 2)
        self.conv3 = torch.nn.Conv2d(in_channels = 32, out_channels = 32, kernel_size = (3,3), stride = 2)

        # Flatten the layer
        self.flatten = torch.nn.Flatten()

        # Create the Full Connections of the NN, FC1 is the connection between the input layer and the 1st hidden layer
        # The input layer size comes from a formula, but the tutorial just gives us 512 here
        self.fc1 = torch.nn.Linear(512, 128)

        # Output layers - Action values/State values
        self.fc2a = torch.nn.Linear(128, action_size)
        self.fc2s = torch.nn.Linear(128, 1)

    # Inherited from Network, forward propogation of the input layer to the output layer
    # Forward propogate the KungFu images to the "eyes", then from "eyes" to FC layers, finally to take actions
    # state here is the image frames
    def forward(self, state):
        # Propogate the signal from the images to the first conv layer
        # Apply rectifier activation function from torch.nn.function
        # Pass through next 2 conv layers
        x = F.relu(self.conv1(state))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))

        # Flatten x
        x = self.flatten(x)

        # Pass through FC layers
        x = F.relu(self.fc1(x))
        action_values = self.fc2a(x)
        state_value = self.fc2s(x).squeeze(-1)
        return action_values, state_value

# Prepare the Atari env
class PreprocessAtari(ObservationWrapper):
    def __init__(self, env, height = 42, width = 42, crop = lambda img: img, dim_order = 'pytorch', color = False, n_frames = 4):
        super(PreprocessAtari, self).__init__(env)
        self.img_size = (height, width)
        self.crop = crop
        self.dim_order = dim_order
        self.color = color
        self.frame_stack = n_frames
        n_channels = 3 * n_frames if color else n_frames
        obs_shape = {'tensorflow': (height, width, n_channels), 'pytorch': (n_channels, height, width)}[dim_order]
        self.observation_space = Box(0.0, 1.0, obs_shape)
        self.frames = np.zeros(obs_shape, dtype = np.float32)

    def reset(self, **kwargs):
        self.frames = np.zeros_like(self.frames)
        obs, info = self.env.reset(**kwargs)
        self.update_buffer(obs)
        return self.frames, info

    # Preprocess images of the env
    def observation(self, img):
        img = self.crop(img)
        img = cv2.resize(img, self.img_size)
        if not self.color:
            if len(img.shape) == 3 and img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        img = img.astype('float32') / 255.
        if self.color:
            self.frames = np.roll(self.frames, shift = -3, axis = 0)
        else:
            self.frames = np.roll(self.frames, shift = -1, axis = 0)
        if self.color:
            self.frames[-3:] = img
        else:
            self.frames[-1] = img
        return self.frames
    
    def update_buffer(self, obs):
        self.frames = self.observation(obs)

def make_env():
    env = gym.make("KungFuMasterDeterministic-v4", render_mode = 'rgb_array')
    env = PreprocessAtari(env, height = 42, width = 42, crop = lambda img: img, dim_order = 'pytorch', color = False, n_frames = 4)
    return env

env = make_env()
state_shape = env.observation_space.shape
number_actions = env.action_space.n

# Init hyperparams
# Learning rate, set its values to 0.0001
# Discount factor (gamma), Represents the present value of future rewards - Low values makes the agent shortsighted (Only consider near rewards)
# How many async agent envs should we have at once?
learning_rate = 1e-4
discount_factor = 0.99
number_environments = 10

# Implementing A3C class
class Agent():
    def __init__(self, action_size):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.action_size = action_size

        # Create the A3C network
        self.network = Network(action_size).to(self.device)

        # Create the Adam optimizer, takes the weights of the network and the learning rate
        self.optimizer = optim.Adam(self.network.parameters(), lr = learning_rate)

    # Act method, select an action based on state
    def act(self, state, deterministic = False):
        # Ensure that our state is in a batch
        if state.ndim == 3:
            state = [state]

        # Convert states into a torch tensor
        state = torch.tensor(state, dtype = torch.float32, device = self.device)

        # Call the Network on the state to get the action values
        action_values, _ = self.network.forward(state)

        # Softmax
        policies = F.softmax(action_values, dim = -1)

        # Return several actions - 1 action per each state in the batch
        # Policy states as a torch tensor, then we detach it from the computational graph, send it to the cpu, and convert it to a numpy arry
        if deterministic:
            return torch.argmax(policies, dim = -1).detach().cpu().numpy()
        return np.array([np.random.choice(len(p), p = p) for p in policies.detach().cpu().numpy()])

    # Called whenever the agent takes a step in the env
    def step(self, state, action, reward, next_state, done):
        batch_size = state.shape[0]

        # Convert inputs into torch tensors
        state = torch.tensor(state, dtype = torch.float32, device = self.device)
        next_state = torch.tensor(next_state, dtype = torch.float32, device = self.device)
        reward = torch.tensor(reward, dtype = torch.float32, device = self.device)
        done = torch.tensor(done, dtype = torch.bool, device = self.device).to(dtype = torch.float32)

        # Call the Network on the state to get the action/state values
        action_values, state_value = self.network.forward(state)
        _, next_state_value = self.network.forward(next_state)
        target_state_value = reward + discount_factor * next_state_value * (1 - done)
        advantage = target_state_value - state_value

        # Compute the losses
        probs = F.softmax(action_values, dim = -1)
        logprobs = F.log_softmax(action_values, dim = -1)
        entropy = -torch.sum(probs * logprobs, axis = -1)
        batch_idx = np.arange(batch_size)
        logp_actions = logprobs[batch_idx, action]
        actor_loss = -(logp_actions * advantage.detach()).mean() - 0.001 * entropy.mean()
        critic_loss = F.mse_loss(target_state_value.detach(), state_value)
        total_loss = actor_loss + critic_loss

        # Reset the optimizer
        self.optimizer.zero_grad()

        # Back prop and update the models params
        total_loss.backward()
        self.optimizer.step()

# Init the agent
agent = Agent(number_actions)

# Evaluate the agent
def evaluate(agent, env, n_episodes = 1):
    episode_rewards = []

    # Loop the episodes
    for _ in range(n_episodes):
        # Init the state
        state, _ = env.reset()
        total_reward = 0

        # Loop until the episode is done
        while True:
            # What should the agent do in this timestep? Play an action, get the next state, and get the reward for the next state
            action = agent.act(state, deterministic = True)
            state, reward, terminated, truncated, _ = env.step(action[0])
            done = terminated or truncated

            # Compute the reward
            total_reward += reward

            if done:
                break

        # Append the reward to the episode rewards
        episode_rewards.append(total_reward)
    return episode_rewards

# Implement the async feature as a batch of envs
class EnvBatch:
    def __init__(self, n_envs = 10):
        self.envs = [make_env() for _ in range(n_envs)]

    # Reset all envs at once
    def reset(self):
        _states = []
        for env in self.envs:
            _states.append(env.reset()[0])
        return np.array(_states)

    # Step in multiple envs simultaneously
    def step(self, actions):
        next_states, rewards, terminated, truncated, infos = map(np.array, zip(*[env.step(a) for env, a in zip(self.envs, actions)]))
        dones = np.logical_or(terminated, truncated)
        for i in range(len(self.envs)):
            if dones[i]:
                next_states[i] = self.envs[i].reset()[0]
        return next_states, rewards, dones, infos

# Start the training loop
import tqdm

env_batch = EnvBatch(number_environments)
batch_states = env_batch.reset()

# Implement a progress bar
with tqdm.trange(0, 500001) as progress_bar:
    for i in progress_bar:
        # Make the agents choose next actions
        batch_actions = agent.act(batch_states)

        # Make the step in the batch of envs
        batch_next_states, batch_rewards, batch_dones, _ = env_batch.step(batch_actions)

        # Stabilize the training by reducing the magnitude of the rewards
        batch_rewards *= 0.01

        # Make the agent step forward
        agent.step(batch_states, batch_actions, batch_rewards, batch_next_states, batch_dones)
        batch_states = batch_next_states

        if i % 100000 == 0:
            print("Average agent reward: ", np.mean(evaluate(agent, env, n_episodes = 10)))

# Visualize the results
import imageio

def show_video_of_model(agent, env):
    state, _ = env.reset()
    done = False
    frames = []
    while not done:
        frame = env.render()
        frames.append(frame)
        action = agent.act(state, deterministic = True)
        state, reward, terminated, truncated, _ = env.step(action[0])
        done = terminated or truncated
    env.close()
    output_path = Path('output') / 'video-v2.mp4'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output_path, frames, fps=30)

show_video_of_model(agent, env)
