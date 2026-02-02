"""
Unit Tests for Trainer Component
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from collie.core.trainer.trainer import Trainer
from collie.contracts.event import Event, EventType, PipelineContext
from collie.core.models import TrainerPayload
from collie._common.exceptions import TrainerError


@pytest.mark.unit
@pytest.mark.trainer
class TestTrainerInitialization:
    """Test Trainer initialization."""
    
    def test_initialization_with_default_parameters(self):
        """Test Trainer initialization with defaults."""
        class ConcreteTrainer(Trainer):
            def handle(self, event: Event) -> Event:
                return event
        
        trainer = ConcreteTrainer()
        assert trainer.description is None
        assert trainer.tags == {"component": "Trainer"}
    
    def test_initialization_with_custom_parameters(self):
        """Test initialization with custom description and tags."""
        class ConcreteTrainer(Trainer):
            def handle(self, event: Event) -> Event:
                return event
        
        trainer = ConcreteTrainer(
            description="Model Training",
            tags={"model": "XGBoost", "version": "v1"}
        )
        assert trainer.description == "Model Training"
        assert trainer.tags == {"model": "XGBoost", "version": "v1"}


@pytest.mark.unit
@pytest.mark.trainer
class TestTrainerHandleMethod:
    """Test Trainer handle method."""
    
    def test_handle_is_abstract(self):
        """Test that handle method must be implemented."""
        # Verify that Trainer cannot be instantiated without handle implementation
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            Trainer()
    
    def test_concrete_implementation_returns_event_with_model(self):
        """Test concrete implementation can return trained model."""
        class ConcreteTrainer(Trainer):
            def handle(self, event: Event) -> Event:
                mock_model = Mock()
                return Event(
                    type=EventType.TRAINING_DONE,
                    payload=TrainerPayload(model=mock_model)
                )
        
        trainer = ConcreteTrainer()
        event = Event(type=EventType.TUNING_DONE, payload=None)
        result = trainer.handle(event)
        
        assert result.type == EventType.TRAINING_DONE
        assert isinstance(result.payload, TrainerPayload)
        assert result.payload.model is not None


@pytest.mark.unit
@pytest.mark.trainer
class TestTrainerRunMethod:
    """Test Trainer run method with MLflow integration."""
    
    @patch('collie.core.trainer.trainer.Trainer.start_run')
    @patch('collie.core.trainer.trainer.Trainer.log_model')
    def test_run_starts_mlflow_run_and_logs_model(self, mock_log_model, mock_start_run):
        """Test that run method starts MLflow run and logs model."""
        mock_context = MagicMock()
        mock_context.info.artifact_uri = "mlflow://artifacts"
        mock_context.info.run_id = "run-123"
        mock_start_run.return_value.__enter__.return_value = mock_context
        mock_start_run.return_value.__exit__.return_value = None
        
        class ConcreteTrainer(Trainer):
            def handle(self, event: Event) -> Event:
                mock_model = Mock()
                return Event(
                    type=EventType.TRAINING_DONE,
                    payload=TrainerPayload(model=mock_model)
                )
        
        trainer = ConcreteTrainer(description="Training", tags={"env": "test"})
        trainer._mlflow_config = Mock()
        
        event = Event(type=EventType.TUNING_DONE, payload=None)
        result = trainer.run(event)
        
        # Verify MLflow run was started
        mock_start_run.assert_called_once()
        call_kwargs = mock_start_run.call_args[1]
        assert call_kwargs['run_name'] == "Trainer"
        assert call_kwargs['description'] == "Training"
        assert call_kwargs['tags'] == {"env": "test"}
        
        # Verify model was logged
        mock_log_model.assert_called_once()
    
    @patch('collie.core.trainer.trainer.Trainer.start_run')
    def test_run_handles_training_errors(self, mock_start_run):
        """Test error handling during training."""
        class ConcreteTrainer(Trainer):
            def handle(self, event: Event) -> Event:
                raise ValueError("Training failed")
        
        mock_context = MagicMock()
        mock_start_run.return_value.__enter__.return_value = mock_context
        mock_start_run.return_value.__exit__.return_value = None
        
        trainer = ConcreteTrainer()
        trainer._mlflow_config = Mock()
        
        event = Event(type=EventType.TUNING_DONE, payload=None)
        
        with pytest.raises(TrainerError, match="Trainer failed"):
            trainer.run(event)


@pytest.mark.unit
@pytest.mark.trainer
class TestTrainerPayloadValidation:
    """Test Trainer payload validation."""
    
    def test_trainer_payload_validation(self):
        """Test that _trainer_payload validates payload type."""
        class ConcreteTrainer(Trainer):
            def handle(self, event: Event) -> Event:
                return event
        
        trainer = ConcreteTrainer()
        
        # Valid payload
        valid_payload = TrainerPayload(model=Mock())
        valid_event = Event(type=EventType.TRAINING_DONE, payload=valid_payload)
        
        result = trainer._trainer_payload(valid_event)
        assert isinstance(result, TrainerPayload)
        assert result.model is not None
    
    def test_invalid_payload_type_raises_error(self):
        """Test that invalid payload type raises TypeError."""
        class ConcreteTrainer(Trainer):
            def handle(self, event: Event) -> Event:
                return event
        
        trainer = ConcreteTrainer()
        invalid_event = Event(type=EventType.TRAINING_DONE, payload="Invalid")
        
        with pytest.raises(TypeError):
            trainer._trainer_payload(invalid_event)


@pytest.mark.unit
@pytest.mark.trainer
class TestTrainerArtifactPath:
    """Test artifact path generation."""
    
    @pytest.mark.skip(reason="artifact_path method not implemented in Trainer")
    def test_artifact_path_returns_correct_uri(self):
        """Test artifact path is correctly formed."""
        class ConcreteTrainer(Trainer):
            def handle(self, event: Event) -> Event:
                return event
        
        trainer = ConcreteTrainer()
        
        mock_run = Mock()
        mock_run.info.artifact_uri = "s3://bucket/artifacts"
        
        path = trainer.artifact_path(mock_run)
        
        assert path == "s3://bucket/artifacts/model"
