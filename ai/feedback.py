import anthropic
import os
from config import Config
from typing import Dict, Any, Optional

class ClaudeAIFeedback:
    """
    Manages interaction with the Claude AI to generate personalized coaching feedback.

    This class handles API requests, processes responses, and formats feedback
    based on user performance metrics, offering both encouragement and playful mockery.
    """

    def __init__(self, config: Config):
        """
        Initializes the ClaudeAIFeedback client with configuration settings.

        Args:
            config: An instance of the Config class containing AI API key and model parameters.
        """
        self._config = config
        self._client: Optional[anthropic.Anthropic] = None
        self._initialize_client()

    def _initialize_client(self) -> None:
        """
        Initializes the Anthropic client using the API key from configuration.

        Raises:
            ValueError: If the Claude API key is not provided or is a placeholder.
        """
        api_key = self._config.CLAUDE_API_KEY
        if not api_key or api_key == "YOUR_CLAUDE_API_KEY_HERE":
            raise ValueError(
                "Claude API key not found. Please set the CLAUDE_API_KEY "
                "environment variable or update config.py."
            )
        try:
            self._client = anthropic.Anthropic(api_key=api_key)
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Anthropic client: {e}")

    def generate_feedback(self, performance_metrics: Dict[str, Any], user_context: Dict[str, Any]) -> str:
        """
        Generates dynamic coaching feedback from Claude AI based on performance metrics.

        The feedback can range from encouraging to playfully mocking, tailored to the
        provided performance data and user context.

        Args:
            performance_metrics: A dictionary containing current exercise performance data
                                 (e.g., 'reps_completed', 'form_score', 'progress').
            user_context: A dictionary containing relevant user information
                          (e.g., 'exercise_name', 'target_reps', 'previous_best').

        Returns:
            A string containing the AI-generated coaching feedback.
        """
        if not self._client:
            return "AI feedback service is not initialized."

        messages = [
            {"role": "user", "content": self._construct_prompt(performance_metrics, user_context)}
        ]

        try:
            response = self._client.messages.create(
                model=self._config.CLAUDE_MODEL_NAME,
                max_tokens=self._config.CLAUDE_MAX_TOKENS,
                temperature=self._config.CLAUDE_TEMPERATURE,
                system=self._config.CLAUDE_SYSTEM_PROMPT,
                messages=messages
            )
            feedback_content = ""
            for block in response.content:
                if block.type == "text":
                    feedback_content += block.text
            return feedback_content.strip()
        except anthropic.APIError as e:
            print(f"Claude API Error: {e}")
            return "Oops! My AI brain is taking a nap. Try again later."
        except Exception as e:
            print(f"An unexpected error occurred while generating AI feedback: {e}")
            return "Couldn't get AI feedback right now. Technical glitch!"

    def _construct_prompt(self, performance_metrics: Dict[str, Any], user_context: Dict[str, Any]) -> str:
        """
        Constructs the prompt string to send to the Claude AI.

        This prompt incorporates detailed performance metrics and user context
        to guide the AI in generating relevant and personalized feedback.

        Args:
            performance_metrics: Dictionary of performance data.
            user_context: Dictionary of user-specific context.

        Returns:
            A string representing the complete prompt for the AI.
        """
        prompt_parts = [
            f"Here's the user's performance data and context for '{user_context.get('exercise_name', 'an exercise')}':"
        ]

        # Add user context
        for key, value in user_context.items():
            prompt_parts.append(f"- {key.replace('_', ' ').title()}: {value}")

        # Add performance metrics
        prompt_parts.append("\nPerformance Metrics:")
        for key, value in performance_metrics.items():
            prompt_parts.append(f"- {key.replace('_', ' ').title()}: {value}")

        prompt_parts.append(
            "\nBased on this, provide concise and engaging coaching feedback. "
            "Mix encouragement with playful mockery, appropriate to the performance."
        )

        return "\n".join(prompt_parts)

if __name__ == "__main__":
    # Example usage for testing
    print("--- Testing ClaudeAIFeedback ---")

    # To run this, ensure CLAUDE_API_KEY environment variable is set
    # or replace "YOUR_CLAUDE_API_KEY_HERE" in config.py with a valid key.
    # A dummy key will lead to a ValueError during client initialization.
    os.environ["CLAUDE_API_KEY"] = os.getenv("CLAUDE_API_KEY", "YOUR_CLAUDE_API_KEY_HERE")

    try:
        app_config = Config()
        feedback_generator = ClaudeAIFeedback(app_config)

        print("\n--- Scenario 1: Great Performance ---")
        metrics_good = {
            "reps_completed": 10,
            "target_reps": 10,
            "form_score": 95,
            "consistency": "Excellent",
            "progress_vs_last_session": "+2 reps"
        }
        context_good = {
            "exercise_name": "Push-ups",
            "target_reps": 10,
            "current_set": 2,
            "previous_best_set": 8
        }
        feedback_good = feedback_generator.generate_feedback(metrics_good, context_good)
        print(f"Feedback (Good): {feedback_good}")

        print("\n--- Scenario 2: Average Performance ---")
        metrics_average = {
            "reps_completed": 7,
            "target_reps": 10,
            "form_score": 70,
            "consistency": "Average",
            "progress_vs_last_session": "No change"
        }
        context_average = {
            "exercise_name": "Squats",
            "target_reps": 10,
            "current_set": 1,
            "previous_best_set": 10
        }
        feedback_average = feedback_generator.generate_feedback(metrics_average, context_average)
        print(f"Feedback (Average): {feedback_average}")

        print("\n--- Scenario 3: Poor Performance ---")
        metrics_poor = {
            "reps_completed": 3,
            "target_reps": 10,
            "form_score": 45,
            "consistency": "Poor",
            "progress_vs_last_session": "-5 reps"
        }
        context_poor = {
            "exercise_name": "Lunges",
            "target_reps": 10,
            "current_set": 3,
            "previous_best_set": 8
        }
        feedback_poor = feedback_generator.generate_feedback(metrics_poor, context_poor)
        print(f"Feedback (Poor): {feedback_poor}")

    except ValueError as e:
        print(f"Configuration Error: {e}")
    except RuntimeError as e:
        print(f"Initialization Error: {e}")
    except Exception as e:
        print(f"An unexpected error occurred during testing: {e}")