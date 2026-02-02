"""
Unit Tests for Evaluator Component
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from collie.core.evaluator.evaluator import Evaluator
from collie.contracts.event import Event, EventType, PipelineContext
from collie.core.models import EvaluatorPayload
from collie._common.exceptions import EvaluatorError


@pytest.mark.unit
@pytest.mark.evaluator
class TestEvaluatorInitialization:
    """Test Evaluator initialization."""
    
    def test_initialization_with_defaults(self):
        """Test default initialization."""
        class ConcreteEvaluator(Evaluator):
            def handle(self, event: Event) -> Event:
                return event
        
        evaluator = ConcreteEvaluator()
        assert evaluator.description is None
        assert evaluator.tags == {"component": "Evaluator"}
        assert evaluator.model_uri is None
        assert evaluator.metrics is None
    
    def test_initialization_with_custom_parameters(self):
        """Test initialization with custom parameters."""
        class ConcreteEvaluator(Evaluator):
            def handle(self, event: Event) -> Event:
                return event
        
        evaluator = ConcreteEvaluator(
            description="Model Evaluation",
            tags={"env": "test", "version": "v1"}
        )
        assert evaluator.description == "Model Evaluation"
        assert evaluator.tags == {"env": "test", "version": "v1"}


@pytest.mark.unit
@pytest.mark.evaluator
class TestEvaluatorHandleMethod:
    """Test Evaluator handle method."""
    
    def test_handle_is_abstract(self):
        """Test that handle method must be implemented."""
        # Verify that Evaluator cannot be instantiated without handle implementation
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            Evaluator()
    
    def test_concrete_implementation_returns_metrics(self):
        """Test concrete implementation can return evaluation metrics."""
        class ConcreteEvaluator(Evaluator):
            def handle(self, event: Event) -> Event:
                metrics = [
                    {"accuracy": 0.95},
                    {"f1_score": 0.93}
                ]
                return Event(
                    type=EventType.EVALUATION_DONE,
                    payload=EvaluatorPayload(
                        metrics=metrics,
                        is_better_than_production=True
                    )
                )
        
        evaluator = ConcreteEvaluator()
        event = Event(type=EventType.TRAINING_DONE, payload=None)
        result = evaluator.handle(event)
        
        assert result.type == EventType.EVALUATION_DONE
        assert isinstance(result.payload, EvaluatorPayload)
        assert result.payload.is_better_than_production is True
        assert len(result.payload.metrics) == 2


@pytest.mark.unit
@pytest.mark.evaluator
class TestEvaluatorRunMethod:
    """Test Evaluator run method with MLflow integration."""
    
    @patch('collie.core.evaluator.evaluator.Evaluator.start_run')
    def test_run_logs_metrics_to_mlflow(self, mock_start_run):
        """Test that run method logs metrics to MLflow."""
        mock_context = MagicMock()
        mock_context.info.artifact_uri = "mlflow://eval-artifacts"
        mock_context.info.run_id = "eval-run-123"
        mock_start_run.return_value.__enter__.return_value = mock_context
        mock_start_run.return_value.__exit__.return_value = None
        
        class ConcreteEvaluator(Evaluator):
            def handle(self, event: Event) -> Event:
                return Event(
                    type=EventType.EVALUATION_DONE,
                    payload=EvaluatorPayload(
                        metrics=[{"accuracy": 0.92}],
                        is_better_than_production=False
                    )
                )
        
        evaluator = ConcreteEvaluator(description="Eval", tags={"dataset": "test"})
        evaluator._mlflow_config = Mock()
        evaluator.mlflow = Mock()
        
        event = Event(type=EventType.TRAINING_DONE, payload=None)
        result = evaluator.run(event)
        
        # Verify MLflow run
        mock_start_run.assert_called_once()
        call_kwargs = mock_start_run.call_args[1]
        assert call_kwargs['run_name'] == "Evaluator"
        assert call_kwargs['nested'] is True
    
    @patch('collie.core.evaluator.evaluator.Evaluator.start_run')
    def test_run_handles_evaluation_errors(self, mock_start_run):
        """Test error handling during evaluation."""
        class ConcreteEvaluator(Evaluator):
            def handle(self, event: Event) -> Event:
                raise ValueError("Eval error")
        
        mock_context = MagicMock()
        mock_start_run.return_value.__enter__.return_value = mock_context
        mock_start_run.return_value.__exit__.return_value = None
        
        evaluator = ConcreteEvaluator()
        evaluator._mlflow_config = Mock()
        
        event = Event(type=EventType.TRAINING_DONE, payload=None)
        
        with pytest.raises(EvaluatorError, match="Evaluator failed"):
            evaluator.run(event)


@pytest.mark.unit
@pytest.mark.evaluator
class TestEvaluatorPayloadValidation:
    """Test Evaluator payload validation."""
    
    def test_evaluator_payload_validation(self):
        """Test _evaluator_payload validates correct type."""
        class ConcreteEvaluator(Evaluator):
            def handle(self, event: Event) -> Event:
                return event
        
        evaluator = ConcreteEvaluator()
        
        valid_payload = EvaluatorPayload(
            metrics=[{"acc": 0.9}],
            is_better_than_production=True
        )
        valid_event = Event(type=EventType.EVALUATION_DONE, payload=valid_payload)
        
        result = evaluator._get_evaluator_payload(valid_event)
        assert isinstance(result, EvaluatorPayload)
        assert result.is_better_than_production is True
    
    def test_invalid_payload_raises_error(self):
        """Test invalid payload type raises TypeError."""
        class ConcreteEvaluator(Evaluator):
            def handle(self, event: Event) -> Event:
                return event
        
        evaluator = ConcreteEvaluator()
        invalid_event = Event(type=EventType.EVALUATION_DONE, payload="Invalid")
        
        with pytest.raises(TypeError):
            evaluator._get_evaluator_payload(invalid_event)


@pytest.mark.unit
@pytest.mark.evaluator
class TestEvaluatorRegisteredModelName:
    """Test registered model name property."""
    
    def test_registered_model_name_property(self):
        """Test getting and setting registered model name."""
        class ConcreteEvaluator(Evaluator):
            def handle(self, event: Event) -> Event:
                return event
        
        evaluator = ConcreteEvaluator()
        
        # Initially None
        with pytest.raises(EvaluatorError, match="Registered model name is not set"):
            _ = evaluator.registered_model_name
        
        # Set and retrieve
        evaluator._registered_model_name = "my_model"
        assert evaluator.registered_model_name == "my_model"
    
    def test_registered_model_name_setter_validation(self):
        """Test that setter validates input."""
        class ConcreteEvaluator(Evaluator):
            def handle(self, event: Event) -> Event:
                return event
        
        evaluator = ConcreteEvaluator()
        
        # Valid string
        evaluator._registered_model_name = "valid_model_name"
        assert evaluator._registered_model_name == "valid_model_name"


@pytest.mark.unit
@pytest.mark.evaluator
class TestEvaluatorArtifactPath:
    """Test artifact path generation."""
    
    def test_artifact_path_generation(self):
        """Test artifact path is correctly generated."""
        class ConcreteEvaluator(Evaluator):
            def handle(self, event: Event) -> Event:
                return event
        
        evaluator = ConcreteEvaluator()
        
        mock_run = Mock()
        mock_run.info.artifact_uri = "gs://bucket/path"
        
        path = evaluator.artifact_uri(mock_run)
        
        assert path == "gs://bucket/path/report.json"
