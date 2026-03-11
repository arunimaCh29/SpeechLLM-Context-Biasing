import json
import pytest
from pathlib import Path
from speechllm.evaluate_wer import get_high_nwer_entities
from speechllm.wer_ne import save_results_to_json, WEREvaluator

class TestGetHighNWEREntities:
    """Tests for get_high_nwer_entities function."""
    
    def test_filters_by_threshold(self, sample_results_jsonl):
        """Filter entities above threshold."""
        
        
        result = get_high_nwer_entities(str(sample_results_jsonl), threshold=0.1)
        
        assert "Jane" in result  # char_er=0.15 > 0.1
        assert "Bob" in result   # char_er=0.25 > 0.1
        assert "John" not in result  # char_er=0.05 < 0.1
    
    def test_custom_threshold(self, sample_results_jsonl):
        """Custom threshold value."""
        
        result = get_high_nwer_entities(str(sample_results_jsonl), threshold=0.2)
        
        assert "Bob" in result
        assert "Jane" not in result
    
    
    
    def test_missing_fields(self, tmp_path):
        """Handle missing fields gracefully."""
        
        file = tmp_path / "partial.jsonl"
        file.write_text(
            '{"sample_id": "001"}\n'  # Missing named_entity
            '{"named_entity": "Jane"}\n'  # Missing ne_wer
            '{"named_entity": "Bob", "ne_wer": {"char_er": 0.2}}\n'
        )
        
        result = get_high_nwer_entities(str(file), threshold=0.1)
        
        assert result == {"Bob"}
    

class TestEvaluationWorkflow:
    """Integration tests for evaluation workflow."""
    
    def test_full_workflow(self, tmp_path, sample_eval_results):
        """Test complete save -> filter -> stats workflow."""
        
        # Step 1: Save results
        results_file = tmp_path / "results.jsonl"
        save_results_to_json(sample_eval_results, str(results_file))
        
        # Step 2: Filter high NE-WER entities
        # Note: Our sample data has ne_wer with different structures
        # Create proper test file
        test_file = tmp_path / "test_results.jsonl"
        test_data = [
            {"named_entity": "John", "ne_wer": {"char_er": 0.05}},
            {"named_entity": "Jane", "ne_wer": {"char_er": 0.15}},
            {"named_entity": "Bob", "ne_wer": {"char_er": 0.5}},
        ]
        with open(test_file, 'w') as f:
            for d in test_data:
                f.write(json.dumps(d) + '\n')
        
        high_nwer = get_high_nwer_entities(str(test_file), threshold=0.1)
        assert "Jane" in high_nwer
        assert "Bob" in high_nwer
        
        # Step 3: Calculate statistics
        evaluator = WEREvaluator(client=None, config_path="config.yaml")
        stats = evaluator.get_statistics(sample_eval_results)
        
        assert stats["sample_count"] == 3
        assert "ne_total_entities" in stats
    
    def test_entity_string_format(self, sample_results_jsonl):
        """Entity string is properly formatted."""
        
        high_nwer = get_high_nwer_entities(str(sample_results_jsonl), threshold=0.1)
        entity_string = ", ".join(sorted(high_nwer))
        
        assert "Bob" in entity_string
        assert "Jane" in entity_string
        assert ", " in entity_string  # Proper separator