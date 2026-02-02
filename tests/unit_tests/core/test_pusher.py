"""
Unit Tests for Pusher Component
"""

import pytest
from unittest.mock import Mock, patch, MagicMock

from collie.core.pusher.pusher import Pusher
from collie.contracts.event import Event, EventType, PipelineContext
from collie.core.models import PusherPayload
from collie.core.enums.ml_models import MLflowModelStage
from collie._common.exceptions import PusherError


@pytest.mark.unit
@pytest.mark.pusher
class TestPusherInitialization:
    """Test Pusher initialization."""
    
    def test_initialization_with_defaults(self):
        """Test default initialization."""
        class ConcretePusher(Pusher):
            def handle(self, event: Event) -> Event:
                return event
        
        pusher = ConcretePusher()
        assert pusher.target_stage == MLflowModelStage.PRODUCTION
        assert pusher.archive_existing_versions is True
        assert pusher.description is None
        assert pusher.tags == {"component": "Pusher"}
    
    def test_initialization_with_custom_parameters(self):
        """Test initialization with custom parameters."""
        class ConcretePusher(Pusher):
            def handle(self, event: Event) -> Event:
                return event
        
        pusher = ConcretePusher(
            target_stage=MLflowModelStage.STAGING,
            archive_existing_versions=False,
            description="Model Deployment",
            tags={"env": "staging", "version": "v2"}
        )
        assert pusher.target_stage == MLflowModelStage.STAGING
        assert pusher.archive_existing_versions is False
        assert pusher.description == "Model Deployment"
        assert pusher.tags == {"env": "staging", "version": "v2"}


@pytest.mark.unit
@pytest.mark.pusher
class TestPusherHandleMethod:
    """Test Pusher handle method."""
    
    def test_handle_is_abstract(self):
        """Test that handle method must be implemented."""
        # Verify that Pusher cannot be instantiated without handle implementation
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            Pusher()
    
    def test_concrete_implementation_returns_model_uri(self):
        """Test concrete implementation can return model URI."""
        class ConcretePusher(Pusher):
            def handle(self, event: Event) -> Event:
                return Event(
                    type=EventType.PUSHER_DONE,
                    payload=PusherPayload(model_uri="runs:/123/model")
                )
        
        pusher = ConcretePusher()
        event = Event(type=EventType.EVALUATION_DONE, payload=None)
        result = pusher.handle(event)
        
        assert result.type == EventType.PUSHER_DONE
        assert isinstance(result.payload, PusherPayload)
        assert result.payload.model_uri == "runs:/123/model"


@pytest.mark.unit
@pytest.mark.pusher
class TestPusherRunMethod:
    """Test Pusher run method with MLflow integration."""
    
    @patch('collie.core.pusher.pusher.Pusher.start_run')
    @patch('collie.core.pusher.pusher.Pusher.register_model')
    @patch('collie.core.pusher.pusher.Pusher.transition_model_version')
    def test_run_registers_and_transitions_model(
        self, mock_transition, mock_register, mock_start_run
    ):
        """Test that run method registers and transitions model."""
        mock_context = MagicMock()
        mock_context.info.artifact_uri = "mlflow://push-artifacts"
        mock_start_run.return_value.__enter__.return_value = mock_context
        mock_start_run.return_value.__exit__.return_value = None
        
        mock_register.return_value = 5  # Version number
        
        class ConcretePusher(Pusher):
            def handle(self, event: Event) -> Event:
                return Event(
                    type=EventType.PUSHER_DONE,
                    payload=PusherPayload(model_uri="runs:/abc/model")
                )
        
        pusher = ConcretePusher(
            target_stage=MLflowModelStage.PRODUCTION,
            archive_existing_versions=True
        )
        pusher._mlflow_config = Mock()
        pusher.mlflow = Mock()
        pusher.registered_model_name = "test_model"
        
        event = Event(type=EventType.EVALUATION_DONE, payload=None)
        event.context.set("pass_evaluation", True)
        event.context.set("model_uri", "runs:/abc/model")
        result = pusher.run(event)
        
        # Verify model was registered
        mock_register.assert_called_once_with(model_name="test_model", model_uri="runs:/abc/model")
        
        # Verify model version was transitioned
        mock_transition.assert_called_once_with(
            registered_model_name="test_model",
            version="5",
            desired_stage=MLflowModelStage.PRODUCTION.value,
            archive_existing_versions_at_stage=True
        )
    
    @patch('collie.core.pusher.pusher.Pusher.start_run')
    def test_run_handles_push_errors(self, mock_start_run):
        """Test error handling during model push."""
        class ConcretePusher(Pusher):
            def handle(self, event: Event) -> Event:
                raise ValueError("Push error")
        
        mock_context = MagicMock()
        mock_start_run.return_value.__enter__.return_value = mock_context
        mock_start_run.return_value.__exit__.return_value = None
        
        pusher = ConcretePusher()
        pusher._mlflow_config = Mock()
        pusher.mlflow = Mock()
        pusher.registered_model_name = "test_model"
        
        event = Event(type=EventType.EVALUATION_DONE, payload=None)
        event.context.set("pass_evaluation", True)
        event.context.set("model_uri", "runs:/123/model")
        
        with pytest.raises(PusherError, match="Pusher failed with error"):
            pusher.run(event)


@pytest.mark.unit
@pytest.mark.pusher
class TestPusherPayloadValidation:
    """Test Pusher payload validation."""
    
    def test_pusher_payload_validation(self):
        """Test _get_pusher_payload validates correct type."""
        class ConcretePusher(Pusher):
            def handle(self, event: Event) -> Event:
                return event
        
        pusher = ConcretePusher()
        
        valid_payload = PusherPayload(model_uri="runs:/123/model")
        valid_event = Event(type=EventType.PUSHER_DONE, payload=valid_payload)
        
        result = pusher._get_pusher_payload(valid_event)
        assert isinstance(result, PusherPayload)
        assert result.model_uri == "runs:/123/model"
    
    def test_invalid_payload_raises_error(self):
        """Test invalid payload type raises TypeError."""
        class ConcretePusher(Pusher):
            def handle(self, event: Event) -> Event:
                return event
        
        pusher = ConcretePusher()
        invalid_event = Event(type=EventType.PUSHER_DONE, payload="Invalid")
        
        with pytest.raises(TypeError):
            pusher._get_pusher_payload(invalid_event)


@pytest.mark.unit
@pytest.mark.pusher
class TestPusherRegisteredModelName:
    """Test registered model name property."""
    
    def test_registered_model_name_property(self):
        """Test getting and setting registered model name."""
        class ConcretePusher(Pusher):
            def handle(self, event: Event) -> Event:
                return event
        
        pusher = ConcretePusher()
        
        # Initially None
        with pytest.raises(PusherError, match="Registered model name is not set"):
            _ = pusher.registered_model_name
        
        # Set and retrieve
        pusher.registered_model_name = "deployed_model"
        assert pusher.registered_model_name == "deployed_model"
    
    def test_registered_model_name_type_validation(self):
        """Test that setter validates string type."""
        class ConcretePusher(Pusher):
            def handle(self, event: Event) -> Event:
                return event
        
        pusher = ConcretePusher()
        
        # Valid string
        pusher.registered_model_name = "my_awesome_model"
        assert pusher._registered_model_name == "my_awesome_model"


@pytest.mark.unit
@pytest.mark.pusher
class TestPusherTargetStage:
    """Test target stage configuration."""
    
    def test_different_target_stages(self):
        """Test pusher can be configured for different stages."""
        class ConcretePusher(Pusher):
            def handle(self, event: Event) -> Event:
                return event
        
        # Production
        pusher_prod = ConcretePusher(target_stage=MLflowModelStage.PRODUCTION)
        assert pusher_prod.target_stage == MLflowModelStage.PRODUCTION
        
        # Staging
        pusher_staging = ConcretePusher(target_stage=MLflowModelStage.STAGING)
        assert pusher_staging.target_stage == MLflowModelStage.STAGING
        
        # Archived
        pusher_archived = ConcretePusher(target_stage=MLflowModelStage.ARCHIVED)
        assert pusher_archived.target_stage == MLflowModelStage.ARCHIVED
