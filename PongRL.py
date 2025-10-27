import streamlit as st
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from collections import deque
import random
import io

# Configuration de la page
st.set_page_config(page_title="Pong RL Trainer", layout="wide")

# ==================== ENVIRONNEMENT PONG ====================
class PongEnv(gym.Env):
    """Environnement Pong personnalisé compatible avec Gym"""
    
    def __init__(self):
        super(PongEnv, self).__init__()
        
        # Dimensions
        self.width = 600
        self.height = 400
        self.paddle_width = 10
        self.paddle_height = 60
        self.ball_size = 10
        
        # Espaces d'action: 0=stay, 1=up, 2=down
        self.action_space = spaces.Discrete(3)
        
        # Espace d'observation: [ball_x, ball_y, ball_vx, ball_vy, paddle1_y, paddle2_y]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, -10, -10, 0, 0]),
            high=np.array([self.width, self.height, 10, 10, self.height, self.height]),
            dtype=np.float32
        )
        
        self.reset()
    
    def reset(self, seed=None):
        super().reset(seed=seed)
        
        # Position de la balle
        self.ball_x = self.width / 2
        self.ball_y = self.height / 2
        
        # Vitesse de la balle
        angle = np.random.uniform(-np.pi/4, np.pi/4)
        speed = 5
        self.ball_vx = speed * np.cos(angle) * np.random.choice([-1, 1])
        self.ball_vy = speed * np.sin(angle)
        
        # Positions des paddles
        self.paddle1_y = self.height / 2
        self.paddle2_y = self.height / 2
        
        self.score1 = 0
        self.score2 = 0
        
        return self._get_obs(), {}
    
    def _get_obs(self):
        return np.array([
            self.ball_x / self.width,
            self.ball_y / self.height,
            self.ball_vx / 10,
            self.ball_vy / 10,
            self.paddle1_y / self.height,
            self.paddle2_y / self.height
        ], dtype=np.float32)
    
    def step(self, actions):
        """actions = (action_player1, action_player2)"""
        action1, action2 = actions
        
        # Mouvement des paddles
        paddle_speed = 5
        if action1 == 1:  # up
            self.paddle1_y = max(self.paddle_height/2, self.paddle1_y - paddle_speed)
        elif action1 == 2:  # down
            self.paddle1_y = min(self.height - self.paddle_height/2, self.paddle1_y + paddle_speed)
        
        if action2 == 1:  # up
            self.paddle2_y = max(self.paddle_height/2, self.paddle2_y - paddle_speed)
        elif action2 == 2:  # down
            self.paddle2_y = min(self.height - self.paddle_height/2, self.paddle2_y + paddle_speed)
        
        # Mouvement de la balle
        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy
        
        # Rebond sur les murs haut/bas
        if self.ball_y <= self.ball_size/2 or self.ball_y >= self.height - self.ball_size/2:
            self.ball_vy *= -1
            self.ball_y = np.clip(self.ball_y, self.ball_size/2, self.height - self.ball_size/2)
        
        reward1, reward2 = 0, 0
        done = False
        
        # Collision avec paddle gauche
        if (self.ball_x <= self.paddle_width + self.ball_size/2 and
            abs(self.ball_y - self.paddle1_y) <= self.paddle_height/2):
            self.ball_vx = abs(self.ball_vx)
            self.ball_x = self.paddle_width + self.ball_size/2
            reward1 = 1
        
        # Collision avec paddle droit
        if (self.ball_x >= self.width - self.paddle_width - self.ball_size/2 and
            abs(self.ball_y - self.paddle2_y) <= self.paddle_height/2):
            self.ball_vx = -abs(self.ball_vx)
            self.ball_x = self.width - self.paddle_width - self.ball_size/2
            reward2 = 1
        
        # Point marqué
        if self.ball_x <= 0:
            self.score2 += 1
            reward1 = -10
            reward2 = 10
            done = True
        elif self.ball_x >= self.width:
            self.score1 += 1
            reward1 = 10
            reward2 = -10
            done = True
        
        return self._get_obs(), (reward1, reward2), done, False, {}
    
    def render(self):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.set_xlim(0, self.width)
        ax.set_ylim(0, self.height)
        ax.set_aspect('equal')
        
        # Paddles
        ax.add_patch(plt.Rectangle((0, self.paddle1_y - self.paddle_height/2), 
                                   self.paddle_width, self.paddle_height, color='blue'))
        ax.add_patch(plt.Rectangle((self.width - self.paddle_width, self.paddle2_y - self.paddle_height/2), 
                                   self.paddle_width, self.paddle_height, color='red'))
        
        # Balle
        ax.add_patch(plt.Circle((self.ball_x, self.ball_y), self.ball_size/2, color='white'))
        
        # Score
        ax.text(self.width/4, self.height - 30, f"P1: {self.score1}", fontsize=16, color='blue')
        ax.text(3*self.width/4, self.height - 30, f"P2: {self.score2}", fontsize=16, color='red')
        
        ax.set_facecolor('black')
        fig.patch.set_facecolor('black')
        
        return fig

# ==================== MODÈLES RL ====================

# Discrétisation pour les méthodes tabulaires
def discretize_state(state, bins=10):
    """Discrétise l'état continu en état discret"""
    discrete = []
    for i, val in enumerate(state):
        bin_val = int(val * bins)
        bin_val = max(0, min(bins-1, bin_val))
        discrete.append(bin_val)
    return tuple(discrete)

# -------- Value Iteration --------
class ValueIteration:
    def __init__(self, n_states, n_actions, gamma=0.9):
        self.n_states = n_states
        self.n_actions = n_actions
        self.gamma = gamma
        self.V = {}
        self.policy = {}
        self.transitions = {}  # (s, a, s') -> count
        self.rewards = {}  # (s, a, s') -> reward
        
    def update(self, state, action, reward, next_state):
        s = discretize_state(state)
        s_next = discretize_state(next_state)
        
        key = (s, action, s_next)
        self.transitions[key] = self.transitions.get(key, 0) + 1
        self.rewards[key] = reward
        
        if s not in self.V:
            self.V[s] = 0
        if s_next not in self.V:
            self.V[s_next] = 0
    
    def train(self, iterations=10):
        for _ in range(iterations):
            delta = 0
            for s in list(self.V.keys()):
                v = self.V[s]
                action_values = []
                
                for a in range(self.n_actions):
                    q_val = 0
                    for key in self.transitions:
                        if key[0] == s and key[1] == a:
                            s_next = key[2]
                            prob = self.transitions[key] / sum([self.transitions.get((s, a, s2), 0) 
                                                                for s2 in self.V.keys()])
                            r = self.rewards[key]
                            q_val += prob * (r + self.gamma * self.V.get(s_next, 0))
                    action_values.append(q_val)
                
                if action_values:
                    self.V[s] = max(action_values)
                    self.policy[s] = np.argmax(action_values)
                    delta = max(delta, abs(v - self.V[s]))
    
    def get_action(self, state):
        s = discretize_state(state)
        return self.policy.get(s, np.random.randint(self.n_actions))

# -------- Policy Iteration --------
class PolicyIteration:
    def __init__(self, n_states, n_actions, gamma=0.9):
        self.n_actions = n_actions
        self.gamma = gamma
        self.V = {}
        self.policy = {}
        self.transitions = {}
        self.rewards = {}
        
    def update(self, state, action, reward, next_state):
        s = discretize_state(state)
        s_next = discretize_state(next_state)
        
        key = (s, action, s_next)
        self.transitions[key] = self.transitions.get(key, 0) + 1
        self.rewards[key] = reward
        
        if s not in self.policy:
            self.policy[s] = np.random.randint(self.n_actions)
        if s not in self.V:
            self.V[s] = 0
    
    def train(self, iterations=5):
        for _ in range(iterations):
            # Policy Evaluation
            for _ in range(10):
                for s in list(self.V.keys()):
                    a = self.policy.get(s, 0)
                    v = 0
                    for key in self.transitions:
                        if key[0] == s and key[1] == a:
                            s_next = key[2]
                            prob = self.transitions[key] / max(1, sum([self.transitions.get((s, a, s2), 0) 
                                                                       for s2 in self.V.keys()]))
                            r = self.rewards[key]
                            v += prob * (r + self.gamma * self.V.get(s_next, 0))
                    self.V[s] = v
            
            # Policy Improvement
            for s in list(self.policy.keys()):
                action_values = []
                for a in range(self.n_actions):
                    q_val = 0
                    for key in self.transitions:
                        if key[0] == s and key[1] == a:
                            s_next = key[2]
                            prob = self.transitions[key] / max(1, sum([self.transitions.get((s, a, s2), 0) 
                                                                       for s2 in self.V.keys()]))
                            r = self.rewards[key]
                            q_val += prob * (r + self.gamma * self.V.get(s_next, 0))
                    action_values.append(q_val)
                
                if action_values:
                    self.policy[s] = np.argmax(action_values)
    
    def get_action(self, state):
        s = discretize_state(state)
        return self.policy.get(s, np.random.randint(self.n_actions))

# -------- Modified Policy Iteration --------
class ModifiedPolicyIteration:
    def __init__(self, n_states, n_actions, gamma=0.9):
        self.n_actions = n_actions
        self.gamma = gamma
        self.V = {}
        self.policy = {}
        self.transitions = {}
        self.rewards = {}
        
    def update(self, state, action, reward, next_state):
        s = discretize_state(state)
        s_next = discretize_state(next_state)
        
        key = (s, action, s_next)
        self.transitions[key] = self.transitions.get(key, 0) + 1
        self.rewards[key] = reward
        
        if s not in self.policy:
            self.policy[s] = np.random.randint(self.n_actions)
        if s not in self.V:
            self.V[s] = 0
    
    def train(self, iterations=5):
        for _ in range(iterations):
            # Truncated Policy Evaluation (only few iterations)
            for _ in range(3):
                for s in list(self.V.keys()):
                    a = self.policy.get(s, 0)
                    v = 0
                    for key in self.transitions:
                        if key[0] == s and key[1] == a:
                            s_next = key[2]
                            prob = self.transitions[key] / max(1, sum([self.transitions.get((s, a, s2), 0) 
                                                                       for s2 in self.V.keys()]))
                            r = self.rewards[key]
                            v += prob * (r + self.gamma * self.V.get(s_next, 0))
                    self.V[s] = v
            
            # Policy Improvement
            for s in list(self.policy.keys()):
                action_values = []
                for a in range(self.n_actions):
                    q_val = 0
                    for key in self.transitions:
                        if key[0] == s and key[1] == a:
                            s_next = key[2]
                            prob = self.transitions[key] / max(1, sum([self.transitions.get((s, a, s2), 0) 
                                                                       for s2 in self.V.keys()]))
                            r = self.rewards[key]
                            q_val += prob * (r + self.gamma * self.V.get(s_next, 0))
                    action_values.append(q_val)
                
                if action_values:
                    self.policy[s] = np.argmax(action_values)
    
    def get_action(self, state):
        s = discretize_state(state)
        return self.policy.get(s, np.random.randint(self.n_actions))

# -------- Q-Learning --------
class QLearning:
    def __init__(self, n_actions, alpha=0.1, gamma=0.9, epsilon=0.1):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.Q = {}
        
    def get_q(self, state, action):
        s = discretize_state(state)
        return self.Q.get((s, action), 0.0)
    
    def update(self, state, action, reward, next_state):
        s = discretize_state(state)
        s_next = discretize_state(next_state)
        
        max_q_next = max([self.Q.get((s_next, a), 0.0) for a in range(self.n_actions)])
        current_q = self.Q.get((s, action), 0.0)
        
        self.Q[(s, action)] = current_q + self.alpha * (reward + self.gamma * max_q_next - current_q)
    
    def get_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        
        s = discretize_state(state)
        q_values = [self.Q.get((s, a), 0.0) for a in range(self.n_actions)]
        return np.argmax(q_values)
    
    def train(self, iterations=1):
        pass  # Q-learning s'entraîne en ligne

# -------- SARSA --------
class SARSA:
    def __init__(self, n_actions, alpha=0.1, gamma=0.9, epsilon=0.1):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.Q = {}
        self.last_state = None
        self.last_action = None
        
    def get_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        
        s = discretize_state(state)
        q_values = [self.Q.get((s, a), 0.0) for a in range(self.n_actions)]
        return np.argmax(q_values)
    
    def update(self, state, action, reward, next_state):
        s = discretize_state(state)
        s_next = discretize_state(next_state)
        
        next_action = self.get_action(next_state)
        
        current_q = self.Q.get((s, action), 0.0)
        next_q = self.Q.get((s_next, next_action), 0.0)
        
        self.Q[(s, action)] = current_q + self.alpha * (reward + self.gamma * next_q - current_q)
    
    def train(self, iterations=1):
        pass

# -------- Monte Carlo --------
class MonteCarlo:
    def __init__(self, n_actions, gamma=0.9, epsilon=0.1):
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon
        self.Q = {}
        self.returns = {}
        self.episode = []
        
    def get_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        
        s = discretize_state(state)
        q_values = [self.Q.get((s, a), 0.0) for a in range(self.n_actions)]
        return np.argmax(q_values)
    
    def update(self, state, action, reward, next_state):
        self.episode.append((state, action, reward))
    
    def train(self, iterations=1):
        if len(self.episode) == 0:
            return
        
        G = 0
        visited = set()
        
        for t in reversed(range(len(self.episode))):
            state, action, reward = self.episode[t]
            s = discretize_state(state)
            G = self.gamma * G + reward
            
            if (s, action) not in visited:
                visited.add((s, action))
                if (s, action) not in self.returns:
                    self.returns[(s, action)] = []
                self.returns[(s, action)].append(G)
                self.Q[(s, action)] = np.mean(self.returns[(s, action)])
        
        self.episode = []

# -------- TD(0) --------
class TD:
    def __init__(self, n_actions, alpha=0.1, gamma=0.9, epsilon=0.1):
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.V = {}
        self.policy = {}
        
    def get_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        
        s = discretize_state(state)
        return self.policy.get(s, np.random.randint(self.n_actions))
    
    def update(self, state, action, reward, next_state):
        s = discretize_state(state)
        s_next = discretize_state(next_state)
        
        v_current = self.V.get(s, 0.0)
        v_next = self.V.get(s_next, 0.0)
        
        self.V[s] = v_current + self.alpha * (reward + self.gamma * v_next - v_current)
        self.policy[s] = action
    
    def train(self, iterations=1):
        pass

# -------- DQN Network --------
class DQNNetwork(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DQNNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, output_dim)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

class DQN:
    def __init__(self, state_dim, n_actions, lr=0.001, gamma=0.9, epsilon=0.1):
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon
        
        self.model = DQNNetwork(state_dim, n_actions)
        self.target_model = DQNNetwork(state_dim, n_actions)
        self.target_model.load_state_dict(self.model.state_dict())
        
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.memory = deque(maxlen=10000)
        self.batch_size = 32
        
    def get_action(self, state):
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.model(state_tensor)
            return q_values.argmax().item()
    
    def update(self, state, action, reward, next_state):
        self.memory.append((state, action, reward, next_state))
    
    def train(self, iterations=1):
        if len(self.memory) < self.batch_size:
            return
        
        for _ in range(iterations):
            batch = random.sample(self.memory, self.batch_size)
            states, actions, rewards, next_states = zip(*batch)
            
            states = torch.FloatTensor(np.array(states))
            actions = torch.LongTensor(actions)
            rewards = torch.FloatTensor(rewards)
            next_states = torch.FloatTensor(np.array(next_states))
            
            current_q = self.model(states).gather(1, actions.unsqueeze(1))
            next_q = self.target_model(next_states).max(1)[0].detach()
            target_q = rewards + self.gamma * next_q
            
            loss = nn.MSELoss()(current_q.squeeze(), target_q)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        
        # Update target network
        self.target_model.load_state_dict(self.model.state_dict())

# -------- Deep Neural Network (Actor-Critic style) --------
class DeepNN(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DeepNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, output_dim)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = torch.relu(self.fc3(x))
        return torch.softmax(self.fc4(x), dim=-1)

class DeepRLAgent:
    def __init__(self, state_dim, n_actions, lr=0.001, gamma=0.9):
        self.n_actions = n_actions
        self.gamma = gamma
        
        self.model = DeepNN(state_dim, n_actions)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.memory = []
        
    def get_action(self, state):
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            probs = self.model(state_tensor)
            return torch.multinomial(probs, 1).item()
    
    def update(self, state, action, reward, next_state):
        self.memory.append((state, action, reward))
    
    def train(self, iterations=1):
        if len(self.memory) == 0:
            return
        
        states, actions, rewards = zip(*self.memory)
        
        # Compute returns
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + self.gamma * G
            returns.insert(0, G)
        
        returns = torch.FloatTensor(returns)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        
        probs = self.model(states)
        log_probs = torch.log(probs.gather(1, actions.unsqueeze(1)).squeeze())
        
        loss = -(log_probs * returns).mean()
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.memory = []

# ==================== INTERFACE STREAMLIT ====================

st.title("🏓 Pong Reinforcement Learning Trainer")
st.markdown("Entraînez différents agents RL pour jouer au Pong!")

# Sidebar pour la configuration
st.sidebar.header("⚙️ Configuration")

models_available = {
    "Random": "random",
    "Value Iteration (VI)": "vi",
    "Policy Iteration (PI)": "pi",
    "Modified Policy Iteration (MPI)": "mpi",
    "Q-Learning": "qlearning",
    "SARSA": "sarsa",
    "Monte Carlo": "montecarlo",
    "TD(0)": "td",
    "DQN": "dqn",
    "Deep RL (Policy Gradient)": "deeprl"
}

model1 = st.sidebar.selectbox("Agent 1 (Bleu - Gauche)", list(models_available.keys()), index=4)
model2 = st.sidebar.selectbox("Agent 2 (Rouge - Droite)", list(models_available.keys()), index=4)

n_episodes = st.sidebar.slider("Nombre d'épisodes", 10, 500, 100)
train_interval = st.sidebar.slider("Intervalle d'entraînement", 1, 10, 5)
max_steps = st.sidebar.slider("Steps max par épisode", 100, 1000, 500)

# Initialisation
if 'env' not in st.session_state:
    st.session_state.env = PongEnv()
    st.session_state.trained = False

env = st.session_state.env

# Création des agents
def create_agent(model_name):
    model_key = models_available[model_name]
    n_actions = 3
    state_dim = 6
    
    if model_key == "random":
        return None
    elif model_key == "vi":
        return ValueIteration(n_states=10**6, n_actions=n_actions)
    elif model_key == "pi":
        return PolicyIteration(n_states=10**6, n_actions=n_actions)
    elif model_key == "mpi":
        return ModifiedPolicyIteration(n_states=10**6, n_actions=n_actions)
    elif model_key == "qlearning":
        return QLearning(n_actions=n_actions)
    elif model_key == "sarsa":
        return SARSA(n_actions=n_actions)
    elif model_key == "montecarlo":
        return MonteCarlo(n_actions=n_actions)
    elif model_key == "td":
        return TD(n_actions=n_actions)
    elif model_key == "dqn":
        return DQN(state_dim=state_dim, n_actions=n_actions)
    elif model_key == "deeprl":
        return DeepRLAgent(state_dim=state_dim, n_actions=n_actions)

# Bouton d'entraînement
if st.sidebar.button("🚀 Lancer l'entraînement", type="primary"):
    st.session_state.trained = False
    
    agent1 = create_agent(model1)
    agent2 = create_agent(model2)
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    scores1 = []
    scores2 = []
    rewards1_history = []
    rewards2_history = []
    
    for episode in range(n_episodes):
        state, _ = env.reset()
        total_reward1 = 0
        total_reward2 = 0
        
        for step in range(max_steps):
            # Sélection des actions
            if agent1 is None:
                action1 = np.random.randint(3)
            else:
                action1 = agent1.get_action(state)
            
            if agent2 is None:
                action2 = np.random.randint(3)
            else:
                action2 = agent2.get_action(state)
            
            # Exécution
            next_state, (reward1, reward2), done, _, _ = env.step((action1, action2))
            
            # Mise à jour des agents
            if agent1 is not None:
                agent1.update(state, action1, reward1, next_state)
            if agent2 is not None:
                agent2.update(state, action2, reward2, next_state)
            
            total_reward1 += reward1
            total_reward2 += reward2
            
            state = next_state
            
            if done:
                break
        
        # Entraînement périodique
        if (episode + 1) % train_interval == 0:
            if agent1 is not None:
                agent1.train(iterations=5)
            if agent2 is not None:
                agent2.train(iterations=5)
        
        scores1.append(env.score1)
        scores2.append(env.score2)
        rewards1_history.append(total_reward1)
        rewards2_history.append(total_reward2)
        
        # Mise à jour de l'affichage
        progress_bar.progress((episode + 1) / n_episodes)
        status_text.text(f"Épisode {episode + 1}/{n_episodes} | Score: {env.score1} - {env.score2}")
    
    st.session_state.trained = True
    st.session_state.agent1 = agent1
    st.session_state.agent2 = agent2
    st.session_state.scores1 = scores1
    st.session_state.scores2 = scores2
    st.session_state.rewards1 = rewards1_history
    st.session_state.rewards2 = rewards2_history
    
    st.success("✅ Entraînement terminé!")

# Affichage des résultats
if st.session_state.trained:
    st.header("📊 Résultats de l'entraînement")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Score total Agent 1", sum(st.session_state.scores1))
    with col2:
        st.metric("Score total Agent 2", sum(st.session_state.scores2))
    with col3:
        st.metric("Victoires Agent 1", sum([1 for s in st.session_state.scores1 if s > 0]))
    with col4:
        st.metric("Victoires Agent 2", sum([1 for s in st.session_state.scores2 if s > 0]))
    
    # Graphiques
    tab1, tab2, tab3 = st.tabs(["📈 Scores", "🎯 Récompenses", "🎮 Simulation"])
    
    with tab1:
        st.subheader("Évolution des scores")
        fig, ax = plt.subplots(figsize=(10, 5))
        episodes = range(1, len(st.session_state.scores1) + 1)
        ax.plot(episodes, st.session_state.scores1, label='Agent 1 (Bleu)', color='blue', alpha=0.7)
        ax.plot(episodes, st.session_state.scores2, label='Agent 2 (Rouge)', color='red', alpha=0.7)
        ax.set_xlabel('Épisode')
        ax.set_ylabel('Score')
        ax.set_title('Scores par épisode')
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        
        # Moyenne mobile
        window = min(20, len(st.session_state.scores1) // 5)
        if window > 1:
            st.subheader(f"Moyenne mobile (fenêtre = {window})")
            fig2, ax2 = plt.subplots(figsize=(10, 5))
            
            scores1_smooth = np.convolve(st.session_state.scores1, np.ones(window)/window, mode='valid')
            scores2_smooth = np.convolve(st.session_state.scores2, np.ones(window)/window, mode='valid')
            
            ax2.plot(range(window, len(st.session_state.scores1) + 1), scores1_smooth, 
                    label='Agent 1 (Bleu)', color='blue', linewidth=2)
            ax2.plot(range(window, len(st.session_state.scores2) + 1), scores2_smooth, 
                    label='Agent 2 (Rouge)', color='red', linewidth=2)
            ax2.set_xlabel('Épisode')
            ax2.set_ylabel('Score moyen')
            ax2.set_title('Tendance des scores (moyenne mobile)')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            st.pyplot(fig2)
    
    with tab2:
        st.subheader("Évolution des récompenses cumulées")
        fig3, ax3 = plt.subplots(figsize=(10, 5))
        episodes = range(1, len(st.session_state.rewards1) + 1)
        ax3.plot(episodes, st.session_state.rewards1, label='Agent 1 (Bleu)', color='blue', alpha=0.7)
        ax3.plot(episodes, st.session_state.rewards2, label='Agent 2 (Rouge)', color='red', alpha=0.7)
        ax3.set_xlabel('Épisode')
        ax3.set_ylabel('Récompense totale')
        ax3.set_title('Récompenses cumulées par épisode')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        st.pyplot(fig3)
        
        # Statistiques
        col1, col2 = st.columns(2)
        with col1:
            st.write("**Agent 1 (Bleu)**")
            st.write(f"- Récompense moyenne: {np.mean(st.session_state.rewards1):.2f}")
            st.write(f"- Récompense max: {np.max(st.session_state.rewards1):.2f}")
            st.write(f"- Récompense min: {np.min(st.session_state.rewards1):.2f}")
        with col2:
            st.write("**Agent 2 (Rouge)**")
            st.write(f"- Récompense moyenne: {np.mean(st.session_state.rewards2):.2f}")
            st.write(f"- Récompense max: {np.max(st.session_state.rewards2):.2f}")
            st.write(f"- Récompense min: {np.min(st.session_state.rewards2):.2f}")
    
    with tab3:
        st.subheader("Simulation en direct")
        st.write("Visualisez une partie entre les agents entraînés")
        
        if st.button("▶️ Lancer une simulation"):
            state, _ = env.reset()
            simulation_placeholder = st.empty()
            
            for step in range(max_steps):
                # Actions des agents
                if st.session_state.agent1 is None:
                    action1 = np.random.randint(3)
                else:
                    action1 = st.session_state.agent1.get_action(state)
                
                if st.session_state.agent2 is None:
                    action2 = np.random.randint(3)
                else:
                    action2 = st.session_state.agent2.get_action(state)
                
                # Step
                state, _, done, _, _ = env.step((action1, action2))
                
                # Affichage toutes les 10 steps pour la performance
                if step % 10 == 0:
                    fig = env.render()
                    simulation_placeholder.pyplot(fig)
                    plt.close(fig)
                
                if done:
                    break
            
            # Affichage final
            fig = env.render()
            simulation_placeholder.pyplot(fig)
            plt.close(fig)
            
            st.success(f"Partie terminée! Score final: {env.score1} - {env.score2}")

# Informations sur les algorithmes
with st.expander("ℹ️ Information sur les algorithmes"):
    st.markdown("""
    ### Algorithmes implémentés:
    
    **Méthodes tabulaires (discrétisation):**
    - **Value Iteration (VI)**: Calcule itérativement la fonction de valeur optimale
    - **Policy Iteration (PI)**: Alterne entre évaluation et amélioration de la politique
    - **Modified Policy Iteration (MPI)**: Version tronquée de PI pour plus d'efficacité
    - **Q-Learning**: Apprentissage TD off-policy avec mise à jour Q(s,a)
    - **SARSA**: Apprentissage TD on-policy
    - **Monte Carlo**: Apprentissage basé sur des épisodes complets
    - **TD(0)**: Temporal Difference avec bootstrap à un pas
    
    **Méthodes à approximation de fonction:**
    - **DQN**: Deep Q-Network avec réseau de neurones et replay buffer
    - **Deep RL**: Réseau profond avec Policy Gradient (Actor-Critic style)
    
    **Random**: Agent qui choisit des actions aléatoires (baseline)
    """)

st.markdown("---")
st.markdown("💡 **Astuce**: Essayez différentes combinaisons d'agents pour voir lesquels performent le mieux!")
st.markdown("🔬 **Note**: Les algorithmes tabulaires utilisent une discrétisation de l'espace d'états pour gérer le problème continu.")