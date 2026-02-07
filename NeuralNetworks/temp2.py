import numpy as np
import matplotlib.pyplot as plt

##############################

# Initiate values
steps = 11
dt = 1
u = np.array([[1], [1]])  # velocity
A = np.eye(2)
B = np.eye(2)
H = np.eye(2)
Q = np.array([[0.3, 0], [0, 0.3]])  # process noise
R = np.array([[0.75, 0], [0, 0.6]]) # measurement noise

mu = np.array([[0], [0]])           # current estimated mean state, initially zero
sigma = np.zeros((2, 2))            # initial covariance, initially zero

# Plotting lists
true_positions = []
measurements = []
kf_estimates = []
motion_predictions = [] 

################

for t in range(steps):
    # Ground Truth (ideal motion)
    if t == 0:
        true_pos = np.array([[0], [0]])
    else:
        true_pos = true_positions[-1] + u  

    # Simulate noise using "random"
    measurement_noise = np.random.normal(0, 0.5, size=(2, 1))
    z = true_pos + measurement_noise

    # Kalman Filter
    mu_pred = A @ mu + B @ u
    sigma_pred = A @ sigma @ A.T + Q
    motion_predictions.append(mu_pred)  # ← NEW: store prediction before update

    residual = z - (H @ mu_pred)
    S = H @ sigma_pred @ H.T + R
    K = sigma_pred @ H.T @ np.linalg.inv(S)
    mu = mu_pred + K @ residual
    sigma = (np.eye(2) - K @ H) @ sigma_pred

    # Store calculated data 
    true_positions.append(true_pos)
    measurements.append(z)
    kf_estimates.append(mu)

##################### 
# flatten the lists for plotting
true_x = [p[0, 0] for p in true_positions]
true_y = [p[1, 0] for p in true_positions]

meas_x = [z[0, 0] for z in measurements]
meas_y = [z[1, 0] for z in measurements]

kf_x = [m[0, 0] for m in kf_estimates]
kf_y = [m[1, 0] for m in kf_estimates]

motion_x = [m[0, 0] for m in motion_predictions]  
motion_y = [m[1, 0] for m in motion_predictions]  

# Plotting
plt.figure(figsize=(8, 8))
plt.plot(true_x, true_y, 'g-', label='Ground Truth')
plt.plot(meas_x, meas_y, 'r.--', label='Measurements (Noisy)')
plt.plot(kf_x, kf_y, 'b-', label='Kalman Filter Estimate')
plt.plot(motion_x, motion_y, 'k--', label='Motion Model Prediction')  # ← NEW
plt.xlabel('X Position')
plt.ylabel('Y Position')
plt.title('Kalman Filter')
plt.axis('equal')
plt.legend()
plt.show()
