import json
import os
from datetime import datetime
from typing import Dict, List, Any, Optional

class MetricsManager:
    """
    Manages the aggregation, storage, and retrieval of user performance metrics
    and exercise statistics.

    Metrics are stored locally in a JSON file. The structure supports multiple users,
    each with a history of training sessions and body measurements.
    """

    def __init__(self, storage_path: str = "fitness_metrics.json"):
        """
        Initializes the MetricsManager and loads existing metrics from the specified
        storage path. If the file does not exist or is invalid, an empty dataset
        is initialized.

        Args:
            storage_path: The file path where metrics will be stored and loaded from.
        """
        self.storage_path = storage_path
        self._metrics_data: Dict[str, Any] = self._load_metrics()

        # Ensure the top-level 'users' key exists
        if "users" not in self._metrics_data:
            self._metrics_data["users"] = {}

    def _load_metrics(self) -> Dict[str, Any]:
        """
        Loads metrics data from the JSON storage file.

        Returns:
            A dictionary containing the loaded metrics data, or an empty dictionary
            if the file does not exist or contains invalid JSON.
        """
        if not os.path.exists(self.storage_path):
            return {}
        try:
            with open(self.storage_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except json.JSONDecodeError:
            print(f"Warning: Could not decode JSON from {self.storage_path}. Initializing with empty data.")
            return {}
        except IOError as e:
            print(f"Warning: Could not read from {self.storage_path} due to an I/O error: {e}. Initializing with empty data.")
            return {}

    def _save_metrics(self) -> None:
        """
        Saves the current in-memory metrics data to the JSON storage file.
        """
        try:
            # Ensure the directory exists before saving
            os.makedirs(os.path.dirname(self.storage_path), exist_ok=True)
            with open(self.storage_path, 'w', encoding='utf-8') as f:
                json.dump(self._metrics_data, f, indent=4)
        except IOError as e:
            print(f"Error: Could not save metrics to {self.storage_path} due to an I/O error: {e}")

    def _ensure_user_exists(self, user_id: str) -> None:
        """
        Ensures that a user's entry exists in the metrics data.

        Args:
            user_id: The unique identifier for the user.
        """
        if user_id not in self._metrics_data["users"]:
            self._metrics_data["users"][user_id] = {
                "sessions": [],
                "body_measurements": []
            }

    def record_session_metrics(self, user_id: str, session_data: Dict[str, Any]) -> None:
        """
        Records metrics for a specific training session for a given user.
        A timestamp is automatically added if not present.

        Args:
            user_id: The unique identifier for the user.
            session_data: A dictionary containing session-specific metrics, e.g.,
                          {'session_id': 'xyz', 'exercise_type': 'pushups',
                           'reps': 10, 'sets': 3, 'performance_score': 0.9}.
        """
        self._ensure_user_exists(user_id)
        
        # Add a timestamp if not already provided
        if "timestamp" not in session_data:
            session_data["timestamp"] = datetime.now().isoformat()
            
        self._metrics_data["users"][user_id]["sessions"].append(session_data)
        self._save_metrics()

    def record_body_measurement(self, user_id: str, measurement_data: Dict[str, Any]) -> None:
        """
        Records body measurement data for a specific user.
        A timestamp is automatically added if not present.

        Args:
            user_id: The unique identifier for the user.
            measurement_data: A dictionary containing body measurement details, e.g.,
                              {'arm_length_cm': 60.5, 'torso_width_cm': 45.2}.
        """
        self._ensure_user_exists(user_id)
        
        # Add a timestamp if not already provided
        if "timestamp" not in measurement_data:
            measurement_data["timestamp"] = datetime.now().isoformat()
            
        self._metrics_data["users"][user_id]["body_measurements"].append(measurement_data)
        self._save_metrics()

    def get_user_metrics(self, user_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves all stored metrics (sessions and body measurements) for a given user.

        Args:
            user_id: The unique identifier for the user.

        Returns:
            A dictionary containing 'sessions' and 'body_measurements' lists for the user,
            or None if the user does not exist.
        """
        return self._metrics_data["users"].get(user_id)

    def get_exercise_statistics(self, user_id: str, exercise_type: Optional[str] = None) -> Dict[str, Any]:
        """
        Aggregates and retrieves statistics for a specific exercise type or all exercises
        for a given user.

        Args:
            user_id: The unique identifier for the user.
            exercise_type: (Optional) The type of exercise to filter statistics by
                           (e.g., "pushups"). If None, statistics for all exercises
                           are aggregated with a breakdown.

        Returns:
            A dictionary containing aggregated statistics, such as total sessions,
            average performance score, etc. Returns an empty dict if user or data
            not found.
        """
        user_data = self._metrics_data["users"].get(user_id)
        if not user_data or not user_data.get("sessions"):
            return {}

        sessions = user_data["sessions"]
        
        if exercise_type:
            filtered_sessions = [s for s in sessions if s.get("exercise_type") == exercise_type]
        else:
            filtered_sessions = sessions

        if not filtered_sessions:
            return {}

        total_reps = sum(s.get("reps", 0) for s in filtered_sessions)
        total_sets = sum(s.get("sets", 0) for s in filtered_sessions)
        
        performance_scores = [s.get("performance_score") for s in filtered_sessions if s.get("performance_score") is not None]
        consistency_scores = [s.get("consistency_score") for s in filtered_sessions if s.get("consistency_score") is not None]

        avg_performance_score = sum(performance_scores) / len(performance_scores) if performance_scores else 0.0
        avg_consistency_score = sum(consistency_scores) / len(consistency_scores) if consistency_scores else 0.0
        best_performance_score = max(performance_scores) if performance_scores else 0.0

        stats: Dict[str, Any] = {
            "total_sessions": len(filtered_sessions),
            "total_reps": total_reps,
            "total_sets": total_sets,
            "avg_performance_score": avg_performance_score,
            "avg_consistency_score": avg_consistency_score,
            "best_performance_score": best_performance_score
        }

        if not exercise_type: # For overall statistics, include breakdown by exercise type
            exercise_breakdown: Dict[str, Dict[str, Any]] = {}
            for session in filtered_sessions:
                exercise = session.get("exercise_type", "unknown_exercise")
                if exercise not in exercise_breakdown:
                    exercise_breakdown[exercise] = {
                        "total_sessions": 0,
                        "total_reps": 0,
                        "total_sets": 0,
                        "performance_scores": [],
                        "consistency_scores": []
                    }
                
                breakdown_entry = exercise_breakdown[exercise]
                breakdown_entry["total_sessions"] += 1
                breakdown_entry["total_reps"] += session.get("reps", 0)
                breakdown_entry["total_sets"] += session.get("sets", 0)
                if session.get("performance_score") is not None:
                    breakdown_entry["performance_scores"].append(session["performance_score"])
                if session.get("consistency_score") is not None:
                    breakdown_entry["consistency_scores"].append(session["consistency_score"])
            
            for exercise, entry in exercise_breakdown.items():
                entry["avg_performance_score"] = sum(entry["performance_scores"]) / len(entry["performance_scores"]) if entry["performance_scores"] else 0.0
                entry["avg_consistency_score"] = sum(entry["consistency_scores"]) / len(entry["consistency_scores"]) if entry["consistency_scores"] else 0.0
                entry["best_performance_score"] = max(entry["performance_scores"]) if entry["performance_scores"] else 0.0
                del entry["performance_scores"]
                del entry["consistency_scores"]
            
            stats["exercise_breakdown"] = exercise_breakdown

        return stats

    def get_latest_body_measurements(self, user_id: str) -> Optional[Dict[str, Any]]:
        """
        Retrieves the most recent body measurements for a given user.

        Args:
            user_id: The unique identifier for the user.

        Returns:
            A dictionary containing the latest body measurement data, including its timestamp,
            or None if no body measurements are recorded for the user.
        """
        user_data = self._metrics_data["users"].get(user_id)
        if not user_data or not user_data.get("body_measurements"):
            return None

        # Assuming measurements are appended chronologically, the last one is the latest.
        return user_data["body_measurements"][-1]


if __name__ == "__main__":
    # Example usage and testing
    metrics_file = "test_fitness_metrics.json"

    # Clean up any previous test file
    if os.path.exists(metrics_file):
        os.remove(metrics_file)

    print("--- Initializing MetricsManager ---")
    manager = MetricsManager(storage_path=metrics_file)

    user_id_1 = "john_doe"
    user_id_2 = "jane_smith"
    user_id_3 = "empty_user" # For testing users with no data

    # --- Record Session Metrics for John Doe ---
    print(f"\n--- Recording sessions for {user_id_1} ---")
    manager.record_session_metrics(user_id_1, {
        "session_id": "s001",
        "exercise_type": "pushups",
        "reps": 15,
        "sets": 3,
        "performance_score": 0.85,
        "consistency_score": 0.90,
        "feedback_summary": "Good start, focus on depth."
    })
    manager.record_session_metrics(user_id_1, {
        "session_id": "s002",
        "exercise_type": "pushups",
        "reps": 18,
        "sets": 3,
        "performance_score": 0.92,
        "consistency_score": 0.95,
        "feedback_summary": "Excellent form!"
    })
    manager.record_session_metrics(user_id_1, {
        "session_id": "s003",
        "exercise_type": "squats",
        "reps": 20,
        "sets": 4,
        "performance_score": 0.78,
        "consistency_score": 0.80,
        "feedback_summary": "Lower squats, but good rhythm."
    })
    manager.record_session_metrics(user_id_1, {
        "session_id": "s004",
        "exercise_type": "pushups",
        "reps": 20,
        "sets": 3,
        "performance_score": 0.98,
        "consistency_score": 0.99,
        "feedback_summary": "You are a pushup master!"
    })


    # --- Record Body Measurements for John Doe ---
    print(f"\n--- Recording body measurements for {user_id_1} ---")
    manager.record_body_measurement(user_id_1, {
        "timestamp": datetime(2023, 1, 1).isoformat(),
        "arm_length_cm": 60.0,
        "torso_width_cm": 45.0
    })
    manager.record_body_measurement(user_id_1, {
        "timestamp": datetime(2023, 3, 15).isoformat(),
        "arm_length_cm": 60.5,
        "torso_width_cm": 45.5,
        "head_circumference_cm": 56.0
    })

    # --- Record Session Metrics for Jane Smith ---
    print(f"\n--- Recording sessions for {user_id_2} ---")
    manager.record_session_metrics(user_id_2, {
        "session_id": "js_s001",
        "exercise_type": "lunges",
        "reps": 12,
        "sets": 2,
        "performance_score": 0.88,
        "consistency_score": 0.91,
        "feedback_summary": "Good balance!"
    })

    # --- Retrieve All Metrics for John Doe ---
    print(f"\n--- Retrieving all metrics for {user_id_1} ---")
    john_metrics = manager.get_user_metrics(user_id_1)
    if john_metrics:
        print(f"John Doe's Sessions: {len(john_metrics['sessions'])} sessions")
        print(f"John Doe's Body Measurements: {len(john_metrics['body_measurements'])} entries")
        # print(json.dumps(john_metrics, indent=4)) # Uncomment to see full data
    else:
        print(f"No metrics found for {user_id_1}")

    # --- Get Exercise Statistics for John Doe (Pushups) ---
    print(f"\n--- Getting pushup statistics for {user_id_1} ---")
    pushup_stats = manager.get_exercise_statistics(user_id_1, "pushups")
    print(json.dumps(pushup_stats, indent=4))

    # --- Get Overall Exercise Statistics for John Doe ---
    print(f"\n--- Getting overall statistics for {user_id_1} ---")
    overall_stats = manager.get_exercise_statistics(user_id_1)
    print(json.dumps(overall_stats, indent=4))
    
    # --- Get Latest Body Measurements for John Doe ---
    print(f"\n--- Getting latest body measurements for {user_id_1} ---")
    latest_measurements = manager.get_latest_body_measurements(user_id_1)
    print(json.dumps(latest_measurements, indent=4))

    # --- Test with non-existent user ---
    print(f"\n--- Testing non-existent user 'non_existent' ---")
    non_existent_metrics = manager.get_user_metrics("non_existent")
    print(f"Metrics for 'non_existent': {non_existent_metrics}")
    non_existent_stats = manager.get_exercise_statistics("non_existent", "pushups")
    print(f"Stats for 'non_existent': {non_existent_stats}")
    non_existent_measurements = manager.get_latest_body_measurements("non_existent")
    print(f"Measurements for 'non_existent': {non_existent_measurements}")

    # --- Test with user that exists but has no data ---
    print(f"\n--- Testing user {user_id_3} with no data ---")
    manager._ensure_user_exists(user_id_3) # Manually create user entry without data
    empty_user_metrics = manager.get_user_metrics(user_id_3)
    print(f"Metrics for {user_id_3}: {empty_user_metrics}")
    empty_user_stats = manager.get_exercise_statistics(user_id_3, "pushups")
    print(f"Stats for {user_id_3}: {empty_user_stats}")
    empty_user_measurements = manager.get_latest_body_measurements(user_id_3)
    print(f"Measurements for {user_id_3}: {empty_user_measurements}")

    # --- Test loading from an existing file ---
    print("\n--- Re-initializing MetricsManager to load from file ---")
    new_manager = MetricsManager(storage_path=metrics_file)
    reloaded_john_metrics = new_manager.get_user_metrics(user_id_1)
    print(f"Reloaded John Doe's Sessions: {len(reloaded_john_metrics['sessions'])} sessions")
    reloaded_john_pushup_stats = new_manager.get_exercise_statistics(user_id_1, "pushups")
    print(f"Reloaded John Doe's pushup stats: {reloaded_john_pushup_stats['total_reps']} total reps")
    
    # --- Test with empty file / corrupt file ---
    print("\n--- Testing with empty/corrupt file ---")
    corrupt_file = "corrupt_metrics.json"
    with open(corrupt_file, "w", encoding='utf-8') as f:
        f.write("{invalid json") # Write invalid JSON

    corrupt_manager = MetricsManager(storage_path=corrupt_file)
    print(f"Corrupt manager's data: {corrupt_manager._metrics_data}")
    os.remove(corrupt_file) # Clean up

    # Clean up test file
    if os.path.exists(metrics_file):
        os.remove(metrics_file)
        print(f"\nCleaned up {metrics_file}")