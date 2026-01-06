import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

# Coordinate setup
nozzle_length = 3.0 # Same as the book
sample_height = 4.0
N_gridpoints = 60
N_timesteps = 1000
x = np.linspace(0,nozzle_length,N_gridpoints)

dx = nozzle_length / N_gridpoints
dt = 0.0 # This will be determined in the loop below

# Define the area function for the nozzle. Since we want dimensionless values, we do not define units for area and instead will use the dimensionless area area_prime
area = 1 + 2.2*(x - 1.5)**2
sonic_area = np.min(area)
area_prime = area / sonic_area # No dimensions

# Initial conditions, these values are provided in the book
rho0 = (1 - 0.3146 * x) # Mass density
T0 = 1 - 0.2314 * x # Temperature
v0 = (0.1 + 1.09*x)*np.sqrt(T0) # Velocity
gamma = 1.4 # Diatomic gas constant
v0[0] = 5.0

# Matrix containing each variable at all points in space and time
# Index 0 - density / rho
# Index 1 - temperature / T
# Index 2 - velocity / V
field_matrix = np.empty( (3,N_timesteps,N_gridpoints) )
field_matrix[0,0,:] = rho0
field_matrix[1,0,:] = T0
field_matrix[2,0,:] = v0

# Enforce boundary values. We will only specify rho and T at the inflow boundary
field_matrix[0,:,0] = rho0[0]
field_matrix[1,:,0] = T0[0]

for i in range(N_timesteps - 1):
    rho_i = field_matrix[0,i,:]
    T_i = field_matrix[1,i,:]
    v_i = field_matrix[2,i,:]

    # Calculate the spatial derivatives
    drho_dx = (1/dx) * (rho_i[2:] - rho_i[1:-1])
    dT_dx = (1/dx) * (T_i[2:] - T_i[1:-1])
    dv_dx = (1/dx) * (v_i[2:] - v_i[1:-1])
    dlnA_dx = (1/dx) * np.log(area_prime[2:] / area_prime[1:-1]) # Use the log rules to turn difference of logarithms into logarithms of quotient

    # Calculate forward time derivatives
    drho_dt = np.zeros_like(rho_i)
    dv_dt = np.zeros_like(v_i)
    dT_dt = np.zeros_like(T_i)

    drho_dt[1:-1] = -rho_i[1:-1] * dv_dx - rho_i[1:-1] * v_i[1:-1] * dlnA_dx - v_i[1:-1] * drho_dx
    dv_dt[1:-1] = -v_i[1:-1] * dv_dx - (1/gamma) * ( dT_dx + (T_i[1:-1] / rho_i[1:-1]) * drho_dx )
    dT_dt[1:-1] = -v_i[1:-1] * dT_dx - (gamma-1) * T_i[1:-1] * (dv_dx + v_i[1:-1] * dlnA_dx)

    # Determine the timestep
    dt_candidates = 0.5 * (dx) / (np.sqrt(T_i) + v_i)
    dt = np.min(dt_candidates)

    # Predicted variables
    rhobar = np.copy(rho_i)
    vbar = np.copy(v_i)
    Tbar = np.copy(T_i)

    rhobar[:] = rho_i + dt * drho_dt
    vbar[:] = v_i + dt * dv_dt
    Tbar[:] = T_i + dt * dT_dt

    # Rearward differences - corrector step
    drhobar_dx = (1 / dx) * (rhobar[1:-1] - rhobar[:-2])
    dTbar_dx = (1 / dx) * (Tbar[1:-1] - Tbar[:-2])
    dvbar_dx = (1 / dx) * (vbar[1:-1] - vbar[:-2])
    dlnAbar_dx = (1/dx) * np.log(area_prime[1:-1] / area_prime[:-2])

    drhobar_dt = np.zeros_like(rho_i)
    dTbar_dt = np.zeros_like(T_i)
    dvbar_dt = np.zeros_like(v_i)

    drhobar_dt[1:-1] = -rhobar[1:-1] * dvbar_dx - rhobar[1:-1] * vbar[1:-1] * dlnAbar_dx - v_i[1:-1] * drhobar_dx
    dvbar_dt[1:-1] = -vbar[1:-1] * dvbar_dx - (1 / gamma) * (dTbar_dx + (Tbar[1:-1] / rhobar[1:-1]) * drhobar_dx)
    dTbar_dt[1:-1] = -vbar[1:-1] * dTbar_dx - (gamma - 1) * Tbar[1:-1] * (dvbar_dx + vbar[1:-1] * dlnAbar_dx)

    # Average derivatives; 2nd-order accurate (see writeup)
    drho_dt_av = 0.5 * (drho_dt + drhobar_dt)
    dT_dt_av = 0.5 * (dT_dt + dTbar_dt)
    dv_dt_av = 0.5 * (dv_dt + dvbar_dt)

    # Using the 2nd-order accurate time derivatives, step the flow-field variables forward by one timestep
    rho_new = rho_i + dt * drho_dt_av
    T_new = T_i + dt * dT_dt_av
    v_new = v_i + dt * dv_dt_av

    # Enforce boundary conditions
    v_new[0] = 2 * v_new[1] - v_new[2]
    v_new[-1] = 2 * v_new[-2] - v_new[-3]
    T_new[-1] = 2 * T_new[-2] - T_new[-3]
    rho_new[-1] = 2 * rho_new[-2] - rho_new[-3]

    field_matrix[0,i+1,:] = rho_new
    field_matrix[1,i+1,:] = T_new
    field_matrix[2,i+1,:] = v_new


# Main plot. This will be used to display the fluid flow
m_fig,axs = plt.subplots(3)
m_fig.suptitle("Nondimensional Flow Variables")
names = [r"Density ($\frac{\rho}{\rho_0}$)",r"Temperature ($\frac{T}{T_0}$)",r"Speed ($M$)"]
plt.tight_layout()
lines = []

for i in range(3):
    line_i, = axs[i].plot(x,field_matrix[i,-1,:])
    axs[i].set_xlabel(r"Position ($\frac{x}{L}$)")
    axs[i].set_ylabel(names[i])
    # axs[i].set_title(names[i])
    axs[i].set_ylim(bottom=0,top=2.0)
    axs[i].grid(visible=True)
    lines.append(line_i)


def animate(frame):
    for i in range(len(lines)):
        lines[i].set_ydata(field_matrix[i,frame,:])  # update the data.
    return lines


ani = animation.FuncAnimation(
    plt.gcf(), animate, interval=20, frames=(N_timesteps - 1),blit=True)

plt.figure(m_fig)
plt.show()

