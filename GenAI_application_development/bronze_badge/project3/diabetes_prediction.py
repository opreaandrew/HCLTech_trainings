"""
3. write a python program to draw the neural network for the the pima indians diabetes prediction problem which was discussed in the class
"""

import matplotlib.pyplot as plt
import numpy as np

def draw_neural_network(layer_sizes, layer_names=None):
    """
    Draw a neural network diagram
    
    Parameters:
    - layer_sizes: list of integers representing number of neurons in each layer
    - layer_names: list of strings for layer labels
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Network parameters
    n_layers = len(layer_sizes)
    v_spacing = 1.0 / max(layer_sizes)  # Vertical spacing between neurons
    h_spacing = 1.0 / (n_layers - 1) if n_layers > 1 else 0.5  # Horizontal spacing between layers
    
    # Draw neurons
    neuron_positions = []
    for layer_idx, layer_size in enumerate(layer_sizes):
        layer_positions = []
        x = layer_idx * h_spacing
        
        for neuron_idx in range(layer_size):
            # Center neurons vertically
            y = (neuron_idx + 0.5) * v_spacing + (1 - layer_size * v_spacing) / 2
            layer_positions.append((x, y))
            
            # Draw neuron circle
            circle = plt.Circle((x, y), v_spacing/4, color='steelblue', ec='darkblue', zorder=4, linewidth=2)
            ax.add_artist(circle)
        
        neuron_positions.append(layer_positions)
    
    # Draw connections between layers
    for layer_idx in range(n_layers - 1):
        for neuron_from in neuron_positions[layer_idx]:
            for neuron_to in neuron_positions[layer_idx + 1]:
                line = plt.Line2D(
                    [neuron_from[0], neuron_to[0]], 
                    [neuron_from[1], neuron_to[1]],
                    c='gray', alpha=0.3, linewidth=0.5, zorder=1
                )
                ax.add_artist(line)
    
    # Add layer labels
    if layer_names:
        for layer_idx, name in enumerate(layer_names):
            x = layer_idx * h_spacing
            ax.text(x, -0.1, name, ha='center', va='top', fontsize=12, fontweight='bold')
    
    # Add neuron counts
    for layer_idx, layer_size in enumerate(layer_sizes):
        x = layer_idx * h_spacing
        ax.text(x, 1.05, f'{layer_size} neurons', ha='center', va='bottom', fontsize=10, color='darkblue')
    
    # Set axis limits and remove ticks
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.2, 1.15)
    ax.axis('off')
    
    # Add title
    plt.title('Neural Network Architecture for Pima Indians Diabetes Prediction', 
              fontsize=16, fontweight='bold', pad=20)
    
    # Add feature labels on the left
    feature_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                     'Insulin', 'BMI', 'Pedigree', 'Age']
    for idx, (x, y) in enumerate(neuron_positions[0]):
        ax.text(x - 0.12, y, feature_names[idx], ha='right', va='center', fontsize=9, style='italic')
    
    # Add output label on the right
    output_x, output_y = neuron_positions[-1][0]
    ax.text(output_x + 0.12, output_y, 'Diabetes\n(0 or 1)', ha='left', va='center', fontsize=10, 
            fontweight='bold', color='darkgreen')
    
    plt.tight_layout()
    return fig, ax


# Define the neural network architecture
layer_sizes = [8, 12, 1]  # 8 input features, 12 hidden neurons, 1 output
layer_names = ['Input Layer', 'Hidden Layer', 'Output Layer']

# Draw the network
fig, ax = draw_neural_network(layer_sizes, layer_names)

# Save the figure
plt.savefig('pima_diabetes_neural_network.png', dpi=150, bbox_inches='tight')
print("Neural network diagram saved as 'pima_diabetes_neural_network.png'")

# Display network info
print("\nPima Indians Diabetes Neural Network Architecture:")
print("=" * 50)
print(f"Input Layer:  {layer_sizes[0]} neurons (8 features)")
print(f"Hidden Layer: {layer_sizes[1]} neurons")
print(f"Output Layer: {layer_sizes[2]} neuron (binary classification)")
print("=" * 50)
print("\nTotal connections:", layer_sizes[0] * layer_sizes[1] + layer_sizes[1] * layer_sizes[2])
print("Features: Pregnancies, Glucose, BloodPressure, SkinThickness,")
print("          Insulin, BMI, DiabetesPedigreeFunction, Age")
print("Output: Diabetes (0 = No, 1 = Yes)")
