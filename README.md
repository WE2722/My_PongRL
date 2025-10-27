# PongRL

A Streamlit-based Reinforcement Learning playground for training agents to play Pong. Supports tabular and deep RL algorithms, with interactive visualization and simulation.

## Features
- Custom Pong environment (Gym-compatible)
- Multiple RL algorithms: Value Iteration, Policy Iteration, Q-Learning, SARSA, Monte Carlo, TD(0), DQN, Deep RL
- Train two agents against each other
- Interactive training and simulation via Streamlit UI
- Score and reward visualization
- Easy agent configuration

## Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the app:
   ```bash
   streamlit run PongRL.py
   ```
3. Configure agents and training parameters in the sidebar, then start training.

## File Structure
- `PongRL.py`: Main Streamlit app and RL agent implementations
- `README.md`: Project documentation
- `requirements.txt`: Python dependencies
- `LICENSE`: License information

## License
See [LICENSE](LICENSE) for details.

## Author
Created by Wiame EL HAFID. For academic and educational use.
