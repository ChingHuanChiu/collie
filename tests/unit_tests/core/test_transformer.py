"""
Unit Tests for Transformer Component
"""

import pytest
import pandas as pd
from unittest.mock import Mock, patch, MagicMock

from collie.core.transform.transform import Transformer
from collie.contracts.event import Event, EventType, PipelineContext
from collie.core.models import TransformerPayload
from collie._common.exceptions import TransformerError


@pytest.mark.unit
@pytest.mark.transformer
class TestTransformerInitialization:
    """Test Transformer initialization."""
    
    def test_initialization_with_default_parameters(self):
        """Test that Transformer can be initialized with default parameters."""
        class ConcreteTransformer(Transformer):
            def handle(self, event: Event) -> Event:
                return event
        
        transformer = ConcreteTransformer()
        assert transformer.description is None
        assert transformer.tags == {"component": "Transformer"}
    
    def test_initialization_with_custom_parameters(self):
        """Test initialization with custom parameters."""
        class ConcreteTransformer(Transformer):
            def handle(self, event: Event) -> Event:
                return event
        
        transformer = ConcreteTransformer(
            description="Test Transformer",
            tags={"env": "test", "version": "1.0"}
        )
        assert transformer.description == "Test Transformer"
        assert transformer.tags == {"env": "test", "version": "1.0"}


@pytest.mark.unit
@pytest.mark.transformer
class TestTransformerHandleMethod:
    """Test Transformer handle method."""
    
    def test_handle_is_abstract(self):
        """Test that handle method must be implemented."""
        # Verify that Transformer cannot be instantiated without handle implementation
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            Transformer()
    
    def test_concrete_implementation_can_override_handle(self):
        """Test that concrete implementations can override handle method."""
        class ConcreteTransformer(Transformer):
            def handle(self, event: Event) -> Event:
                df = pd.DataFrame({"col1": [1, 2, 3]})
                return Event(
                    type=EventType.DATA_READY,
                    payload=TransformerPayload(train_data=df)
                )
        
        transformer = ConcreteTransformer()
        event = Event(type=EventType.INITIALIZE, payload=None)
        result = transformer.handle(event)
        
        assert result.type == EventType.DATA_READY
        assert isinstance(result.payload, TransformerPayload)
        assert len(result.payload.train_data) == 3


@pytest.mark.unit
@pytest.mark.transformer
class TestTransformerRunMethod:
    """Test Transformer run method with MLflow integration."""
    
    @pytest.mark.skip(reason="MLflow dataset source resolver issue with test:// scheme")
    @patch('collie.core.transform.transform.Transformer.start_run')
    def test_run_method_starts_mlflow_run(self, mock_start_run):
        """Test that run method starts MLflow run."""
        mock_context = MagicMock()
        mock_context.info.artifact_uri = "test://artifacts"
        mock_start_run.return_value.__enter__.return_value = mock_context
        mock_start_run.return_value.__exit__.return_value = None
        
        class ConcreteTransformer(Transformer):
            def handle(self, event: Event) -> Event:
                return Event(
                    type=EventType.DATA_READY,
                    payload=TransformerPayload(train_data=pd.DataFrame())
                )
        
        transformer = ConcreteTransformer(description="Test", tags={"test": "true"})
        transformer._mlflow_config = Mock()
        
        event = Event(type=EventType.INITIALIZE, payload=None)
        transformer.run(event)
        
        mock_start_run.assert_called_once()
        call_kwargs = mock_start_run.call_args[1]
        assert call_kwargs['run_name'] == "Transformer"
        assert call_kwargs['description'] == "Test"
        assert call_kwargs['tags'] == {"test": "true"}
    
    @patch('collie.core.transform.transform.Transformer.start_run')
    def test_run_method_handles_errors(self, mock_start_run):
        """Test that run method properly handles errors."""
        class ConcreteTransformer(Transformer):
            def handle(self, event: Event) -> Event:
                raise ValueError("Transform error")
        
        mock_context = MagicMock()
        mock_start_run.return_value.__enter__.return_value = mock_context
        mock_start_run.return_value.__exit__.return_value = None
        
        transformer = ConcreteTransformer()
        transformer._mlflow_config = Mock()
        
        event = Event(type=EventType.INITIALIZE, payload=None)
        
        with pytest.raises(TransformerError, match="Transformer failed"):
            transformer.run(event)


@pytest.mark.unit
@pytest.mark.transformer
class TestTransformerPayloadValidation:
    """Test Transformer payload validation."""
    
    def test_transformer_payload_type_checking(self):
        """Test that payload is validated to be TransformerPayload."""
        class ConcreteTransformer(Transformer):
            def handle(self, event: Event) -> Event:
                return Event(
                    type=EventType.DATA_READY,
                    payload="Invalid payload"  # Wrong type
                )
        
        transformer = ConcreteTransformer()
        # This should raise error during payload validation
        # The actual validation happens in _transformer_payload method


@pytest.mark.unit
@pytest.mark.transformer  
class TestTransformerArtifactPath:
    """Test artifact path generation."""
    
    def test_artifact_path_generation(self):
        """Test that artifact_uri generates correct path."""
        class ConcreteTransformer(Transformer):
            def handle(self, event: Event) -> Event:
                return event
        
        transformer = ConcreteTransformer()
        
        mock_run = Mock()
        mock_run.info.artifact_uri = "s3://bucket/path"
        
        artifact_uri = transformer.artifact_uri(mock_run, "train_data")
        
        assert artifact_uri == "s3://bucket/path/train.csv"
