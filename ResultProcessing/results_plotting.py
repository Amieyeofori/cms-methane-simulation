import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
import logging

# Configure module logger
logger = logging.getLogger(__name__)


def create_timeline_visualization(efficiency_metrics, output_dir):
    """
    Create a timeline visualization of detection and repair events.

    Parameters:
    -----------
    efficiency_metrics : dict
        Dictionary of detection efficiency metrics by program

    output_dir : str
        Directory to save the visualization
    """
    logger.info("Creating timeline visualization of detection and repair events")

    # Create figure for each program
    for program_name, metrics in efficiency_metrics.items():
        try:
            # Skip if no component metrics
            if 'component_metrics' not in metrics:
                continue

            # Create figure
            fig, ax = plt.subplots(figsize=(14, 8))

            # Get component metrics
            comp_metrics = metrics['component_metrics']

            # Define colors for different component types
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

            # Set up data for cumulative plot
            days = np.arange(1, 366)  # Assuming 1 year simulation
            cumulative_detections = np.zeros(len(days))
            cumulative_repairs = np.zeros(len(days))

            # Add mock data for visualization (would be replaced with real data in production)
            # In a real implementation, this would use actual detection/repair timestamps
            for i, (comp_name, comp_data) in enumerate(comp_metrics.items()):
                detected_count = comp_data.get('detected_count', 0)
                repairs_count = comp_data.get('repairs_completed', 0)

                # Generate synthetic detection times based on average detection time
                avg_detection_time = comp_data.get('avg_detection_time', 30)
                if np.isnan(avg_detection_time) or avg_detection_time <= 0:
                    avg_detection_time = 30  # Default to 30 days if no data

                # Generate random detection times with exponential distribution
                detection_days = np.random.exponential(avg_detection_time, detected_count)
                detection_days = np.clip(detection_days, 1, 365).astype(int)

                # Generate repair times (detection time + repair delay)
                avg_repair_delay = comp_data.get('avg_repair_time', 7)
                if np.isnan(avg_repair_delay) or avg_repair_delay <= 0:
                    avg_repair_delay = 7  # Default to 7 days if no data

                # Only repair what was detected
                repair_days = []
                for detection_day in detection_days[:repairs_count]:
                    repair_delay = np.random.exponential(avg_repair_delay)
                    repair_day = min(365, int(detection_day + repair_delay))
                    repair_days.append(repair_day)

                # Create scatter plot for detections
                color = colors[i % len(colors)]
                ax.scatter(detection_days, [i + 1] * len(detection_days),
                           marker='o', color=color, alpha=0.7,
                           label=f"{comp_name} Detections ({detected_count})")

                # Create scatter plot for repairs
                if repair_days:
                    ax.scatter(repair_days, [i + 1] * len(repair_days),
                               marker='x', color=color, s=80, linewidth=2,
                               label=f"{comp_name} Repairs ({len(repair_days)})")

                # Update cumulative counts
                for day in detection_days:
                    cumulative_detections[day - 1:] += 1

                for day in repair_days:
                    cumulative_repairs[day - 1:] += 1

            # Add cumulative lines on twin axis
            ax2 = ax.twinx()
            ax2.plot(days, cumulative_detections, 'b-', linewidth=2, label='Cumulative Detections')
            ax2.plot(days, cumulative_repairs, 'g-', linewidth=2, label='Cumulative Repairs')

            # Set axis labels and title
            ax.set_xlabel('Simulation Day', fontsize=12)
            ax.set_ylabel('Component Type', fontsize=12)
            ax2.set_ylabel('Cumulative Count', fontsize=12)
            ax.set_title(f'Detection and Repair Timeline: {program_name}', fontsize=16)

            # Set y-ticks to component names
            ax.set_yticks(range(1, len(comp_metrics) + 1))
            ax.set_yticklabels(list(comp_metrics.keys()))

            # Set grid
            ax.grid(True, linestyle='--', alpha=0.3)

            # Create combined legend
            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left', bbox_to_anchor=(1.05, 1))

            # Adjust layout and save
            fig.tight_layout()
            plt.savefig(os.path.join(output_dir, f"{program_name}_timeline.png"), dpi=300, bbox_inches='tight')
            plt.close(fig)

            logger.info(f"Created timeline visualization for program {program_name}")

        except Exception as e:
            logger.error(f"Error creating timeline visualization for program {program_name}: {e}")

    # Create comparison figure for all programs
    try:
        fig, ax = plt.subplots(figsize=(12, 6))

        # Set up data
        prog_names = list(efficiency_metrics.keys())
        x = np.arange(len(prog_names))
        width = 0.35

        # Extract metrics
        detections = [metrics.get('overall_detected_count', 0) for metrics in efficiency_metrics.values()]
        repairs = [metrics.get('overall_repairs_completed', 0) for metrics in efficiency_metrics.values()]

        # Create grouped bar chart for detection and repair counts
        ax.bar(x - width / 2, detections, width, label='Detections', color='#5DA5DA')
        ax.bar(x + width / 2, repairs, width, label='Repairs', color='#60BD68')

        # Add values as text
        for i, value in enumerate(detections):
            ax.text(i - width / 2, value + 0.5, str(value), ha='center', va='bottom')

        for i, value in enumerate(repairs):
            ax.text(i + width / 2, value + 0.5, str(value), ha='center', va='bottom')

        # Calculate detection and repair ratio for secondary axis
        detection_rates = [metrics.get('overall_detection_rate', 0) for metrics in efficiency_metrics.values()]
        repair_rates = [metrics.get('overall_repair_rate', 0) for metrics in efficiency_metrics.values()]

        # Create secondary axis for percentages
        ax2 = ax.twinx()
        ax2.plot(x, detection_rates, 'bo-', linewidth=2, label='Detection Rate (%)')
        ax2.plot(x, repair_rates, 'go-', linewidth=2, label='Repair Rate (%)')
        ax2.set_ylim(0, 110)  # 0-100% with some margin

        # Add values as text
        for i, value in enumerate(detection_rates):
            ax2.text(i, value + 2, f"{value:.1f}%", ha='center', va='bottom', color='blue')

        for i, value in enumerate(repair_rates):
            ax2.text(i, value - 4, f"{value:.1f}%", ha='center', va='top', color='green')

        # Set labels and title
        ax.set_ylabel('Count', fontsize=12)
        ax2.set_ylabel('Rate (%)', fontsize=12)
        ax.set_xlabel('Program', fontsize=12)
        ax.set_title('Detection and Repair Performance Comparison', fontsize=16)

        # Set x-ticks
        ax.set_xticks(x)
        ax.set_xticklabels(prog_names)

        # Add legends
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

        # Adjust layout and save
        fig.tight_layout()
        plt.savefig(os.path.join(output_dir, "detection_repair_comparison.png"), dpi=300)
        plt.close(fig)

        logger.info("Created detection and repair comparison visualization")

    except Exception as e:
        logger.error(f"Error creating detection and repair comparison visualization: {e}")

def analyze_detection_efficiency(timeseries_data, output_dir, repair_data=None):
    """
    Analyze detection efficiency from time series data.

    Parameters:
    -----------
    timeseries_data : dict
        Dictionary of time series data by program

    output_dir : str
        Directory to save the results and plots

    repair_data : dict, optional
        Dictionary of repair data by program

    Returns:
    --------
    dict
        Dictionary of detection efficiency metrics by program
    """
    logger.info("Analyzing detection efficiency and repair statistics")

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    efficiency_metrics = {}

    try:
        for program_name, program_data in timeseries_data.items():
            # Skip Null program
            if program_name == 'Null':
                continue

            # Convert to DataFrame if not already
            if not isinstance(program_data, pd.DataFrame):
                program_data = pd.DataFrame(program_data)

            # Calculate metrics for each component type
            comp_metrics = {}

            for comp_name in program_data['comp_name'].unique():
                comp_data = program_data[program_data['comp_name'] == comp_name]

                # Calculate time to detection
                detection_times = []
                detection_events = 0
                repairs_completed = 0
                repair_times = []

                for _, row in comp_data.iterrows():
                    # Process detection data
                    if 'time_to_detection' in row and not pd.isna(row['time_to_detection']):
                        detection_times.append(row['time_to_detection'])

                    if 'detection_events' in row and not pd.isna(row['detection_events']):
                        detection_events += row['detection_events']
                    elif 'detected' in row and row['detected']:
                        detection_events += 1

                    # Process repair data if available
                    if 'repaired' in row and row['repaired']:
                        repairs_completed += 1

                    if 'time_to_repair' in row and not pd.isna(row['time_to_repair']):
                        repair_times.append(row['time_to_repair'])

                # Calculate detection metrics
                if detection_times:
                    avg_detection_time = np.mean(detection_times)
                    median_detection_time = np.median(detection_times)
                else:
                    avg_detection_time = np.nan
                    median_detection_time = np.nan

                # Calculate detection rate
                detected_count = comp_data['detected'].sum() if 'detected' in comp_data.columns else 0
                total_count = len(comp_data)
                detection_rate = (detected_count / total_count) * 100 if total_count > 0 else 0

                # Calculate repair metrics
                if repair_times:
                    avg_repair_time = np.mean(repair_times)
                    median_repair_time = np.median(repair_times)
                else:
                    avg_repair_time = np.nan
                    median_repair_time = np.nan

                repair_rate = (repairs_completed / detected_count) * 100 if detected_count > 0 else 0

                # Store metrics
                comp_metrics[comp_name] = {
                    # Detection metrics
                    'avg_detection_time': avg_detection_time,
                    'median_detection_time': median_detection_time,
                    'detection_rate': detection_rate,
                    'detected_count': detected_count,
                    'detection_events': detection_events,
                    'total_count': total_count,

                    # Repair metrics
                    'repairs_completed': repairs_completed,
                    'repair_rate': repair_rate,
                    'avg_repair_time': avg_repair_time,
                    'median_repair_time': median_repair_time
                }

            # Calculate overall metrics
            overall_detected = sum(m['detected_count'] for m in comp_metrics.values())
            overall_detection_events = sum(m['detection_events'] for m in comp_metrics.values())
            overall_repairs = sum(m['repairs_completed'] for m in comp_metrics.values())
            overall_total = sum(m['total_count'] for m in comp_metrics.values())

            overall_detection_rate = (overall_detected / overall_total) * 100 if overall_total > 0 else 0
            overall_repair_rate = (overall_repairs / overall_detected) * 100 if overall_detected > 0 else 0

            # Calculate average detection and repair times across all components
            all_detection_times = []
            all_repair_times = []

            for metrics in comp_metrics.values():
                if not np.isnan(metrics['avg_detection_time']):
                    # Weight by number of detections
                    all_detection_times.extend([metrics['avg_detection_time']] * metrics['detected_count'])

                if not np.isnan(metrics['avg_repair_time']):
                    # Weight by number of repairs
                    all_repair_times.extend([metrics['avg_repair_time']] * metrics['repairs_completed'])

            overall_avg_detection_time = np.mean(all_detection_times) if all_detection_times else np.nan
            overall_avg_repair_time = np.mean(all_repair_times) if all_repair_times else np.nan

            # Store program metrics
            efficiency_metrics[program_name] = {
                'component_metrics': comp_metrics,
                'overall_detection_rate': overall_detection_rate,
                'overall_detected_count': overall_detected,
                'overall_detection_events': overall_detection_events,
                'overall_total_count': overall_total,
                'overall_avg_detection_time': overall_avg_detection_time,

                'overall_repair_rate': overall_repair_rate,
                'overall_repairs_completed': overall_repairs,
                'overall_avg_repair_time': overall_avg_repair_time
            }

            logger.debug(f"Analyzed detection and repair metrics for program {program_name}")

            # Create component detection rate plot
            if comp_metrics:
                fig, ax = plt.subplots(figsize=(10, 6))

                # Prepare data for plotting
                comp_names = list(comp_metrics.keys())
                detection_rates = [comp_metrics[comp]['detection_rate'] for comp in comp_names]

                # Create bar chart
                ax.bar(comp_names, detection_rates, color='skyblue')

                # Set plot properties
                ax.set_title(f'Detection Rates by Component Type: {program_name}', fontsize=16)
                ax.set_xlabel('Component Type', fontsize=12)
                ax.set_ylabel('Detection Rate (%)', fontsize=12)
                ax.set_ylim(0, 100)

                # Add value labels
                for i, rate in enumerate(detection_rates):
                    ax.text(i, rate + 2, f'{rate:.1f}%', ha='center', fontsize=10)

                # Save figure
                plot_file = os.path.join(output_dir, f"{program_name}_detection_rates.png")
                fig.tight_layout()
                fig.savefig(plot_file, dpi=300)
                plt.close(fig)

            # Create detection and repair timeline plot
            fig, ax = plt.subplots(figsize=(12, 6))

            # Prepare data for plotting
            x = np.arange(len(comp_metrics))
            width = 0.35

            # Extract metrics
            comp_names = list(comp_metrics.keys())
            detections = [comp_metrics[comp]['detected_count'] for comp in comp_names]
            repairs = [comp_metrics[comp]['repairs_completed'] for comp in comp_names]

            # Create grouped bar chart
            ax.bar(x - width / 2, detections, width, label='Detections', color='#5DA5DA')
            ax.bar(x + width / 2, repairs, width, label='Repairs', color='#60BD68')

            # Set plot properties
            ax.set_title(f'Detections vs Repairs by Component: {program_name}', fontsize=16)
            ax.set_xlabel('Component Type', fontsize=12)
            ax.set_ylabel('Count', fontsize=12)
            ax.set_xticks(x)
            ax.set_xticklabels(comp_names)
            ax.legend()

            # Add value labels
            for i, count in enumerate(detections):
                ax.text(i - width / 2, count + 0.1, str(count), ha='center', fontsize=10)

            for i, count in enumerate(repairs):
                ax.text(i + width / 2, count + 0.1, str(count), ha='center', fontsize=10)

            # Save figure
            plot_file = os.path.join(output_dir, f"{program_name}_detections_repairs.png")
            fig.tight_layout()
            fig.savefig(plot_file, dpi=300)
            plt.close(fig)

        # Create comparison plot for detection rates
        if efficiency_metrics:
            fig, ax = plt.subplots(figsize=(12, 6))

            # Prepare data for plotting
            prog_names = list(efficiency_metrics.keys())
            detection_rates = [efficiency_metrics[prog]['overall_detection_rate'] for prog in prog_names]
            repair_rates = [efficiency_metrics[prog]['overall_repair_rate'] for prog in prog_names]

            # Set up bar positions
            x = np.arange(len(prog_names))
            width = 0.35

            # Create grouped bar chart
            ax.bar(x - width / 2, detection_rates, width, label='Detection Rate', color='#5DA5DA')
            ax.bar(x + width / 2, repair_rates, width, label='Repair Rate', color='#60BD68')

            # Set plot properties
            ax.set_title('Detection and Repair Rates by Program', fontsize=16)
            ax.set_xlabel('Program', fontsize=12)
            ax.set_ylabel('Rate (%)', fontsize=12)
            ax.set_xticks(x)
            ax.set_xticklabels(prog_names)
            ax.set_ylim(0, 110)  # Give some space for labels
            ax.legend()

            # Add value labels
            for i, rate in enumerate(detection_rates):
                ax.text(i - width / 2, rate + 2, f'{rate:.1f}%', ha='center', fontsize=10)

            for i, rate in enumerate(repair_rates):
                ax.text(i + width / 2, rate + 2, f'{rate:.1f}%', ha='center', fontsize=10)

            # Save figure
            plot_file = os.path.join(output_dir, "program_detection_repair_rates.png")
            fig.tight_layout()
            fig.savefig(plot_file, dpi=300)
            plt.close(fig)

            logger.info("Created detection and repair comparison plots")

    except Exception as e:
        logger.error(f"Error analyzing detection efficiency: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())

    return efficiency_metrics