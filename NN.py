import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
from extractspeed import SpeedReader
from TrackAnalyzer import TrackAnalyzer
import time
import pyautogui
import os
import pickle
import datetime

class DQN(nn.Module):
    """
    Neural network for Q-learning.
    
    This network takes the game state as input and outputs Q-values for each possible action.

    Args:
        input_size (int): The size of the input layer.
        output_size (int): The size of the output layer.
    """
    def __init__(self, input_size, output_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(input_size, 16)
        self.fc2 = nn.Linear(16, 16)
        self.fc3 = nn.Linear(16, output_size)

    def forward(self, x):
        """
        Forward pass through the network.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor.
        """
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class TrackmaniaAI:
    """
    AI agent for playing Trackmania using reinforcement learning.
    
    This class handles action selection, network updates, and replay memory management.

    Args:
        input_size (int): The size of the input state vector (9 distances + 1 speed).
        output_size (int): The number of possible actions.
    """
    def __init__(self, input_size, output_size):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy_net = DQN(input_size, output_size).to(self.device)
        self.target_net = DQN(input_size, output_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.policy_net.parameters())
        self.memory = deque(maxlen=10000)
        self.batch_size = 64
        self.gamma = 0.99
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995

        self.speed_reader = SpeedReader(63, 95, 200, 162)
        self.track_analyzer = TrackAnalyzer()
        self.current_action = None  # Track the current action

    def get_state(self):
        """
        Capture the current game state.

        Returns:
            numpy.ndarray: The current state vector (9 distances + 1 speed).
        """
        distances = self.track_analyzer.find_distances()
        _, speed = self.speed_reader.get_raw_and_smoothed_speed()
        state = [speed] + list(distances.values())
        return np.array(state, dtype=np.float32)

    def choose_action(self, state):
        """
        Select an action using an epsilon-greedy policy.

        Args:
            state (numpy.ndarray): The current state vector.

        Returns:
            int: The chosen action (0: No action, 1: Left, 2: Right, 3: Accelerate, 4: Left + Accelerate, 5: Right + Accelerate).
        """
        if random.random() < self.epsilon:
            return random.randint(0, 5)
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor)
            return q_values.argmax().item()

    def take_action(self, action):
        """
        Execute the chosen action in the game environment.

        Args:
            action (int): The action to take (0: No action, 1: Left, 2: Right, 3: Accelerate, 4: Left + Accelerate, 5: Right + Accelerate).
        """
        # Release keys if the action changes
        if self.current_action is not None and self.current_action != action:
            self.release_keys(self.current_action)

        self.current_action = action

        if action == 1:  # Left
            pyautogui.keyDown('left')
        elif action == 2:  # Right
            pyautogui.keyDown('right')
        elif action == 3:  # Accelerate
            pyautogui.keyDown('up')
        elif action == 4:  # Left + Accelerate
            pyautogui.keyDown('left')
            pyautogui.keyDown('up')
        elif action == 5:  # Right + Accelerate
            pyautogui.keyDown('right')
            pyautogui.keyDown('up')

    def release_keys(self, action):
        """
        Release the keys associated with the given action.

        Args:
            action (int): The action whose keys should be released.
        """
        if action == 1:  # Left
            pyautogui.keyUp('left')
        elif action == 2:  # Right
            pyautogui.keyUp('right')
        elif action == 3:  # Accelerate
            pyautogui.keyUp('up')
        elif action == 4:  # Left + Accelerate
            pyautogui.keyUp('left')
            pyautogui.keyUp('up')
        elif action == 5:  # Right + Accelerate
            pyautogui.keyUp('right')
            pyautogui.keyUp('up')

    def train(self, num_episodes, save_interval=10, load_file=None, update_progress_callback=None, stop_event=None):
        """
        Train the agent for a specified number of episodes.

        Args:
            num_episodes (int): The number of episodes to train for.
            save_interval (int): Number of episodes between each save.
            load_file (str, optional): Path to a file to load the state from.
            update_progress_callback (callable, optional): Callback function to update the GUI.
            stop_event (threading.Event, optional): Event to signal stopping the training.
        """
        if load_file:
            self.load_state(load_file)

        for episode in range(num_episodes):
            if stop_event and stop_event.is_set():
                print("Training stopped.")
                self.release_keys(self.current_action)  # Release keys when stopping
                break

            state = self.get_state()
            total_reward = 0

            for _ in range(1000):  # Limit each episode to 1000 steps
                if stop_event and stop_event.is_set():
                    print("Training stopped.")
                    self.release_keys(self.current_action)  # Release keys when stopping
                    break

                action = self.choose_action(state)
                self.take_action(action)

                next_state = self.get_state()
                reward = self.calculate_reward(next_state)
                total_reward += reward

                self.memory.append((state, action, reward, next_state))
                state = next_state

                if self.is_episode_finished():
                    self.release_keys(self.current_action)  # Release keys at the end of an episode
                    break

            self.optimize_model()  # Optimize at the end of the episode

            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            print(f"Episode {episode + 1}, Total Reward: {total_reward}, Epsilon: {self.epsilon:.2f}")

            if update_progress_callback:
                update_progress_callback(episode + 1, num_episodes, total_reward, self.epsilon)

            if (episode + 1) % save_interval == 0:
                self.save_state()

    def optimize_model(self):
        """
        Perform one step of optimization on the DQN.
        """
        if len(self.memory) < self.batch_size:
            return

        transitions = random.sample(self.memory, self.batch_size)
        batch = list(zip(*transitions))

        state_batch = torch.FloatTensor(batch[0]).to(self.device)
        action_batch = torch.LongTensor(batch[1]).unsqueeze(1).to(self.device)
        reward_batch = torch.FloatTensor(batch[2]).unsqueeze(1).to(self.device)
        next_state_batch = torch.FloatTensor(batch[3]).to(self.device)

        q_values = self.policy_net(state_batch).gather(1, action_batch)
        next_q_values = self.target_net(next_state_batch).max(1)[0].unsqueeze(1).detach()
        expected_q_values = reward_batch + self.gamma * next_q_values

        loss = nn.MSELoss()(q_values, expected_q_values)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def calculate_reward(self, state):
        """
        Calculate the reward based on the current state.

        Args:
            state (numpy.ndarray): The current state vector.

        Returns:
            float: The calculated reward.
        """
        speed = state[0]
        distances = state[1:]
        
        speed_reward = speed / 100  # Normalize speed reward
        distance_penalty = -sum(5 / d for d in distances if d < 20) / len(distances)
        
        return speed_reward + distance_penalty

    def is_episode_finished(self):
        """
        Check if the current episode has finished.

        Returns:
            bool: True if the episode is finished, False otherwise.
        """
        return False  # Placeholder implementation

    def update_target_network(self):
        """
        Update the target network with the policy network's weights.
        """
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save_state(self, filename=None):
        """
        Save the current state of the AI to a single file.

        Args:
            filename (str, optional): The name of the file to save to. If not provided, a timestamp will be used.

        Returns:
            str: The filename of the saved state.
        """
        if filename is None:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"trackmania_ai_state_{timestamp}.pkl"

        state = {
            'policy_net_state_dict': self.policy_net.state_dict(),
            'target_net_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'memory': list(self.memory),
            'input_size': self.policy_net.fc1.in_features,
            'output_size': self.policy_net.fc3.out_features
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(state, f)
        
        print(f"State saved to {filename}")
        return filename

    def load_state(self, filename):
        """
        Load a previously saved state of the AI from a file.

        Args:
            filename (str): Path to the saved state file.

        Returns:
            bool: True if the state was successfully loaded, False otherwise.
        """
        if not os.path.exists(filename):
            print(f"No saved state found at {filename}")
            return False

        with open(filename, 'rb') as f:
            state = pickle.load(f)
        
        # Recreate the policy and target networks with the correct input/output sizes
        input_size = state['input_size']
        output_size = state['output_size']
        self.policy_net = DQN(input_size, output_size).to(self.device)
        self.target_net = DQN(input_size, output_size).to(self.device)
        
        self.policy_net.load_state_dict(state['policy_net_state_dict'])
        self.target_net.load_state_dict(state['target_net_state_dict'])
        self.optimizer = optim.Adam(self.policy_net.parameters())
        self.optimizer.load_state_dict(state['optimizer_state_dict'])
        self.epsilon = state['epsilon']
        self.memory = deque(state['memory'], maxlen=10000)
        
        print(f"State loaded from {filename}")
        return True

if __name__ == "__main__":
    input_size = 10  # 9 distances + 1 speed
    output_size = 6  # 0: No action, 1: Left, 2: Right, 3: Accelerate, 4: Left + Accelerate, 5: Right + Accelerate
    
    ai = TrackmaniaAI(input_size, output_size)
    
    # To start a new training session:
    ai.train(num_episodes=100, save_interval=10)
    
    # To continue from a saved file:
    # ai.train(num_episodes=100, save_interval=10, load_file='trackmania_ai_state_20230515_120000.pkl')