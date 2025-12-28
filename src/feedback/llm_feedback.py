"""
LLM-Powered Feedback Generator for Ballet Analysis.

Uses OpenAI/Anthropic API to generate natural, encouraging feedback
with proper ballet terminology.
"""

import os
import json
import yaml
from pathlib import Path
from typing import Dict, List, Optional


def load_config(config_path: str = 'configs/feedback.yaml') -> dict:
    """Load feedback configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class FeedbackGenerator:
    """
    Generates ballet feedback using LLM or templates.
    
    Supports:
    - OpenAI (gpt-4o-mini, gpt-4)
    - Template fallback
    """
    
    def __init__(self, config_path: str = 'configs/feedback.yaml'):
        self.config = load_config(config_path)
        self.llm_enabled = self.config['llm']['enabled']
        self.client = None
        
        # Joint name mapping
        self.joint_names = self.config.get('joint_names', {})
        self.ballet_terms = self.config.get('ballet_terms', {})
        self.templates = self.config.get('templates', {})
        self.thresholds = self.config.get('thresholds', {})
        
        # Initialize LLM if enabled
        if self.llm_enabled:
            self._init_llm()
    
    def _init_llm(self):
        """Initialize LLM client."""
        provider = self.config['llm']['provider']
        api_key_env = self.config['llm']['api_key_env']
        api_key = os.environ.get(api_key_env)
        
        if not api_key:
            print(f"⚠ {api_key_env} not set. Falling back to templates.")
            self.llm_enabled = False
            return
        
        if provider == 'openai':
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=api_key)
                print(f"✓ LLM initialized: {self.config['llm']['model']}")
            except ImportError:
                print("⚠ OpenAI not installed. Run: pip install openai")
                self.llm_enabled = False
        else:
            print(f"⚠ Provider {provider} not supported")
            self.llm_enabled = False
    
    def _format_corrections(self, deviations: Dict[str, float]) -> str:
        """Format deviation data as text for LLM prompt."""
        lines = []
        for joint_name, deviation in deviations.items():
            if deviation['magnitude'] > self.thresholds.get('position_significant', 0.1):
                direction = ', '.join(deviation.get('direction', ['off-position']))
                lines.append(f"- {joint_name}: {deviation['magnitude']:.2f} deviation ({direction})")
        return '\n'.join(lines) if lines else "No significant deviations detected."
    
    def _call_llm(self, prompt: str) -> str:
        """Call LLM API."""
        try:
            response = self.client.chat.completions.create(
                model=self.config['llm']['model'],
                messages=[
                    {"role": "system", "content": "You are a professional ballet instructor providing encouraging, constructive feedback."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.config['llm']['temperature'],
                max_tokens=self.config['llm']['max_tokens']
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"⚠ LLM error: {e}")
            return None
    
    def _template_feedback(self, quality_scores: dict, deviations: list) -> str:
        """Generate feedback using templates (fallback)."""
        lines = []
        
        # Quality assessment
        avg = (quality_scores['smoothness'] + quality_scores['balance'] + quality_scores['symmetry']) / 3
        
        if avg >= 8:
            lines.append("✅ Excellent work! Your technique shows great promise.")
        elif avg >= 6:
            lines.append("👍 Good effort! Keep practicing to refine your form.")
        else:
            lines.append("Keep working on it! Every practice session makes you better.")
        
        # Individual scores
        for metric in ['smoothness', 'balance', 'symmetry']:
            score = quality_scores[metric]
            if score >= self.thresholds.get('quality_high', 7.5):
                template_key = f"{metric}_good"
            else:
                template_key = f"{metric}_needs_work"
            if template_key in self.templates:
                lines.append(self.templates[template_key])
        
        # Corrections
        if deviations:
            lines.append("\n🔧 Focus areas:")
            for dev in deviations[:3]:
                joint = dev.get('joint', 'Unknown')
                mag = dev.get('magnitude', 0)
                if mag > 0.4:
                    lines.append(f"  • Pay extra attention to your {joint.lower()}")
                elif mag > 0.2:
                    lines.append(f"  • Minor adjustment needed in your {joint.lower()}")
        
        return '\n'.join(lines)
    
    def generate(
        self,
        quality_scores: dict,
        deviations: list,
        pose_name: Optional[str] = None
    ) -> str:
        """
        Generate feedback for ballet performance.
        
        Args:
            quality_scores: {'smoothness': float, 'balance': float, 'symmetry': float}
            deviations: List of {'joint': str, 'magnitude': float, 'direction': list}
            pose_name: Optional pose name for context
            
        Returns:
            Natural language feedback string
        """
        # Format deviation data
        corrections_text = ""
        for dev in deviations[:5]:
            joint = dev.get('joint', 'Unknown')
            mag = dev.get('magnitude', 0)
            dirs = ', '.join(dev.get('direction', [])) if dev.get('direction') else 'slightly off'
            corrections_text += f"- {joint}: deviation of {mag:.2f} ({dirs})\n"
        
        if not corrections_text:
            corrections_text = "No significant corrections needed."
        
        # Try LLM first
        if self.llm_enabled and self.client:
            prompt = self.config['llm_prompt'].format(
                smoothness=quality_scores['smoothness'],
                balance=quality_scores['balance'],
                symmetry=quality_scores['symmetry'],
                corrections=corrections_text
            )
            
            llm_response = self._call_llm(prompt)
            if llm_response:
                return llm_response
        
        # Fallback to templates
        if self.config['llm'].get('fallback_to_templates', True):
            return self._template_feedback(quality_scores, deviations)
        
        return "Unable to generate feedback."


def generate_feedback_for_predictions(
    quality_scores: dict,
    joint_deviations,  # numpy array (25, 3)
    joint_names: list = None
) -> str:
    """
    Convenience function to generate feedback from model predictions.
    
    Args:
        quality_scores: {'smoothness': float, 'balance': float, 'symmetry': float}
        joint_deviations: numpy array of shape (25, 3)
        joint_names: List of 25 joint names
    """
    import numpy as np
    
    if joint_names is None:
        joint_names = [
            'Pelvis', 'Spine', 'Neck', 'Head',
            'L_Shoulder', 'L_Elbow', 'L_Wrist', 'L_Hand',
            'R_Shoulder', 'R_Elbow', 'R_Wrist', 'R_Hand',
            'L_Hip', 'L_Knee', 'L_Ankle', 'L_Foot',
            'R_Hip', 'R_Knee', 'R_Ankle', 'R_Foot',
            'Spine1', 'L_Finger', 'L_Thumb', 'R_Finger', 'R_Thumb'
        ]
    
    # Convert deviations to list of dicts
    dev_mags = np.linalg.norm(joint_deviations, axis=-1)
    top_indices = np.argsort(dev_mags)[-5:][::-1]  # Top 5
    
    deviations = []
    for idx in top_indices:
        if dev_mags[idx] > 0.1:
            dev = joint_deviations[idx]
            direction = []
            if abs(dev[0]) > 0.05:
                direction.append('left' if dev[0] > 0 else 'right')
            if abs(dev[1]) > 0.05:
                direction.append('up' if dev[1] > 0 else 'down')
            if abs(dev[2]) > 0.05:
                direction.append('forward' if dev[2] > 0 else 'backward')
            
            deviations.append({
                'joint': joint_names[idx] if idx < len(joint_names) else f'Joint_{idx}',
                'magnitude': float(dev_mags[idx]),
                'direction': direction
            })
    
    # Generate feedback
    generator = FeedbackGenerator()
    return generator.generate(quality_scores, deviations)


# Demo
if __name__ == '__main__':
    # Test with sample data
    quality = {'smoothness': 6.3, 'balance': 5.7, 'symmetry': 6.5}
    deviations = [
        {'joint': 'Left Wrist', 'magnitude': 0.45, 'direction': ['left', 'down']},
        {'joint': 'Right Elbow', 'magnitude': 0.32, 'direction': ['forward']},
        {'joint': 'Left Knee', 'magnitude': 0.28, 'direction': ['right']}
    ]
    
    generator = FeedbackGenerator()
    feedback = generator.generate(quality, deviations)
    
    print("Generated Feedback:")
    print("-" * 40)
    print(feedback)
