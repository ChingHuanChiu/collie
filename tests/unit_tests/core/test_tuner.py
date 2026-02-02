"""
Unit Tests for Tuner Component
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from collie.core.tuner.tuner import Tuner
from collie.contracts.event import Event, EventType, PipelineContext
from collie.core.models import TunerPayload
from collie._common.exceptions import TunerError


@pytest.mark.unit
@pytest.mark.tuner
class TestTunerInitialization:
    """Test Tuner initialization."""
    
    def test_initialization_with_defaults(self):
        """Test default initialization."""
        class ConcreteTuner(Tuner):
            def handle(self, event: Event) -> Event:
                return event
        
        tuner = ConcreteTuner()
        assert tuner.description is None
        assert tuner.tags == {"component": "Tuner"}
    
    def test_initialization_with_custom_parameters(self):
        """Test initialization with custom parameters."""
        class ConcreteTuner(Tuner):
            def handle(self, event: Event) -> Event:
                return event
        
        tuner = ConcreteTuner(
            description="Hyperparameter Optimization",
            tags={"algorithm": "bayesian", "trials": "100"}
        )
        assert tuner.description == "Hyperparameter Optimization"
        assert tuner.tags == {"algorithm": "bayesian", "trials": "100"}


@pytest.mark.unit
@pytest.mark.tuner
class TestTunerHandleMethod:
    """Test Tuner handle method."""
    
    def test_handle_is_abstract(self):
        """Test that handle method must be implemented."""
        # Verify that Tuner cannot be instantiated without handle implementation
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            Tuner()
    
    def test_concrete_implementation_returns_hyperparameters(self):
        """Test concrete implementation can return tuned hyperparameters."""
        class ConcreteTuner(Tuner):
            def handle(self, event: Event) -> Event:
                hyperparams = {
                    "learning_rate": 0.01,
                    "batch_size": 32,
                    "epochs": 100
                }
                return Event(
                    type=EventType.TUNING_DONE,
                    payload=TunerPayload(hyperparameters=hyperparams)
                )
        
        tuner = ConcreteTuner()
        event = Event(type=EventType.DATA_READY, payload=None)
        result = tuner.handle(event)
        
        assert result.type == EventType.TUNING_DONE
        assert isinstance(result.payload, TunerPayload)
        assert result.payload.hyperparameters["learning_rate"] == 0.01


@pytest.mark.unit
@pytest.mark.tuner
class TestTunerRunMethod:
    """Test Tuner run method with MLflow integration."""
    
    @patch('collie.core.tuner.tuner.Tuner.start_run')
    def test_run_logs_hyperparameters_to_mlflow(self, mock_start_run):
        """Test that run method logs hyperparameters to MLflow."""
        mock_context = MagicMock()
        mock_context.info.artifact_uri = "mlflow://artifacts"
        mock_context.info.run_id = "tune-run-123"
        mock_start_run.return_value.__enter__.return_value = mock_context
        mock_start_run.return_value.__exit__.return_value = None
        
        class ConcreteTuner(Tuner):
            def handle(self, event: Event) -> Event:
                return Event(
                    type=EventType.TUNING_DONE,
                    payload=TunerPayload(hyperparameters={"lr": 0.001})
                )
        
        tuner = ConcreteTuner(description="Tuning", tags={"method": "grid"})
        tuner._mlflow_config = Mock()
        tuner.mlflow = Mock()
        
        event = Event(type=EventType.DATA_READY, payload=None)
        result = tuner.run(event)
        
        # Verify MLflow run
        mock_start_run.assert_called_once()
        call_kwargs = mock_start_run.call_args[1]
        assert call_kwargs['run_name'] == "Tuner"
        assert call_kwargs['nested'] is True
    
    @patch('collie.core.tuner.tuner.Tuner.start_run')
    def test_run_handles_tuning_errors(self, mock_start_run):
        """Test error handling during tuning."""
        class ConcreteTuner(Tuner):
            def handle(self, event: Event) -> Event:
                raise ValueError("Tuning error")
        
        mock_context = MagicMock()
        mock_start_run.return_value.__enter__.return_value = mock_context
        mock_start_run.return_value.__exit__.return_value = None
        
        tuner = ConcreteTuner()
        tuner._mlflow_config = Mock()
        
        event = Event(type=EventType.DATA_READY, payload=None)
        
        with pytest.raises(TunerError, match="Tuner failed"):
            tuner.run(event)


@pytest.mark.unit
@pytest.mark.tuner
class TestTunerPayloadValidation:
    """Test Tuner payload validation."""
    
    def test_tuner_payload_validation(self):
        """Test _tuner_payload validates correct type."""
        class ConcreteTuner(Tuner):
            def handle(self, event: Event) -> Event:
                return event
        
        tuner = ConcreteTuner()
        
        valid_payload = TunerPayload(hyperparameters={"lr": 0.01})
        valid_event = Event(type=EventType.TUNING_DONE, payload=valid_payload)
        
        result = tuner._tuner_payload(valid_event)
        assert isinstance(result, TunerPayload)
        assert "lr" in result.hyperparameters
    
    def test_invalid_payload_raises_error(self):
        """Test invalid payload type raises TypeError."""
        class ConcreteTuner(Tuner):
            def handle(self, event: Event) -> Event:
                return event
        
        tuner = ConcreteTuner()
        invalid_event = Event(type=EventType.TUNING_DONE, payload="Invalid")
        
        with pytest.raises(TypeError):
            tuner._tuner_payload(invalid_event)


@pytest.mark.unit
@pytest.mark.tuner
class TestTunerArtifactPath:
    """Test artifact path generation."""
    
    def test_artifact_path_generation(self):
        """Test artifact path is correctly generated."""
        class ConcreteTuner(Tuner):
            def handle(self, event: Event) -> Event:
                return event
        
        tuner = ConcreteTuner()
        
        mock_run = Mock()
        mock_run.info.artifact_uri = "file:///path/to/artifacts"
        
        path = tuner.artifact_path(mock_run)
        
        assert path == "file:///path/to/artifacts/hyperparameters.json"
