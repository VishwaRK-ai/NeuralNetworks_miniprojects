import gym
import random
from gym import spaces

class Environment(gym.Env):
    def __init__(self):
        # Observation format: (player sum, dealer faceup card, has roboace)
        self.observation_space = spaces.Tuple((
            spaces.Discrete(33),   # player_sum: 0 to 32
            spaces.Discrete(11),   # dealer_card: 1 to 10
            spaces.Discrete(2)     # has_roboace: 0 or 1
        ))

        # Actions: 0 = HIT (draw a card), 1 = STICK (stop drawing)
        self.action_space = spaces.Discrete(2)

        # Hands of player and dealer
        self.player = []
        self.dealer = []

        # Whether the game is over
        self.done = False

        # Start a new game
        self.reset()

    def draw_card(self):
        # Draw a card randomly from the deck
        return random.choice([1,2,3,4,5,6,7,8,9,10,10,10,10])  # Face cards = 10, Ace = 1

    def hand_value(self, hand):
        total = sum(hand)
        has_ace = 1 in hand

        # Use Ace as 11 if it doesn't bust
        if has_ace and total + 10 <= 25:
            return total + 10, True
        else:
            return total, False

    def _get_obs(self):
        player_sum, roboace = self.hand_value(self.player)
        dealer_card = self.dealer[0]  # Show only dealer's face up card
        return (player_sum, dealer_card, int(roboace))

    def reset(self):
        self.player = [self.draw_card(), self.draw_card()]
        self.dealer = [self.draw_card(), self.draw_card()]
        self.done = False
        return self._get_obs()

    def step(self, action):
        if self.done:
            return self._get_obs(), 0, self.done, {}

        if action == 0:  # HIT
            self.player.append(self.draw_card())
            player_sum, _ = self.hand_value(self.player)

            if player_sum > 25:
                self.done = True
                return self._get_obs(), -1, self.done, {}
            else:
                return self._get_obs(), 0, self.done, {}

        elif action == 1:  # STICK
            self.done = True

            # Dealer draws until reaching at least 20
            dealer_sum, _ = self.hand_value(self.dealer)
            while dealer_sum < 20:
                self.dealer.append(self.draw_card())
                dealer_sum, _ = self.hand_value(self.dealer)

            player_sum, _ = self.hand_value(self.player)

            # Decide outcome
            if dealer_sum > 25:
                reward = 1
            elif dealer_sum < player_sum:
                reward = 1
            elif dealer_sum > player_sum:
                reward = -1
            else:
                reward = 0

            return self._get_obs(), reward, self.done, {}



if __name__ == "__main__":
    env = Environment()
    obs = env.reset()
    print("Starting RoboCards")
    print("Initial observation:", obs)

    done = False
    while not done:
        action = env.action_space.sample()  # Randomly choose HIT or STICK
        obs, reward, done, _ = env.step(action)

        print(f"Action: {'HIT' if action == 0 else 'STICK'}")
        print(f"Observation: {obs}")
        print(f"Reward: {reward}")
        print("---")

    print("Game over")
