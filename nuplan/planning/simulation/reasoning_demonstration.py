from __future__ import annotations

import json
import lzma
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from nuplan.common.utils.io_utils import save_buffer


@dataclass
class ReasoningDemonstration:
    """Reasoning demonstration."""

    # Following fields are the training data for VLA model.
    id: str
    images: List[str]
    # TODO: figure out a better way of store system prompt messages. Since all are
    # the same, we don't need to store them but just load them in the training data loader.
    messages: List[Dict[str, str]]
    
    def get_timeframe_index(self) -> int:
        """
        Get the timeframe index (iteration) within the scenario for this demonstration.
        
        :return: Timeframe index, or 0 if not found.
        """
        if self.messages and len(self.messages) > 0:
            return self.messages[0].get('timeframe_index', 0)
        return 0

@dataclass
class DemonstrationFile:
    """File container for multiple ReasoningDemonstrations."""

    # path to save the scenario demonstration.
    file_path: Path
    demonstrations: List[ReasoningDemonstration]
    # Flag to enable LZMA compression. Default is False for readable JSON format.
    use_compression: bool = False

    def _dump_to_json(self) -> None:
        """
        Dump file into JSON format (compressed or uncompressed based on use_compression flag).
        """
        # Convert list of ReasoningDemonstration dataclasses to list of dictionaries
        demonstrations_list = [
            {
                'id': demo.id,
                'images': demo.images,
                'messages': demo.messages,
            }
            for demo in self.demonstrations
        ]
        
        json_string = json.dumps(demonstrations_list, indent=2, ensure_ascii=False)
        
        if self.use_compression:
            # Save as compressed LZMA format (.json.xz)
            json_bytes = json_string.encode('utf-8')
            save_buffer(self.file_path, lzma.compress(json_bytes, preset=0))
        else:
            # Save as readable JSON format (.json)
            json_bytes = json_string.encode('utf-8')
            save_buffer(self.file_path, json_bytes)

    def save_to_file(self) -> None:
        """
        Dump reasoning demonstration into file.
        """
        self._dump_to_json()

    @classmethod
    def load_data(cls, file_path: Path) -> DemonstrationFile:
        """
        Load demonstration file with multiple reasoning demonstrations.
        Automatically detects whether the file is compressed (.xz) or uncompressed (.json).
        """
        file_path = Path(file_path)
        
        # Determine if file is compressed based on extension
        is_compressed = file_path.suffix == '.xz' or str(file_path).endswith('.json.xz')
        
        if is_compressed:
            # Load compressed LZMA format
            with lzma.open(str(file_path), "rb") as f:
                json_bytes = f.read()
                json_string = json_bytes.decode('utf-8')
                demonstrations_list = json.loads(json_string)
        else:
            # Load regular JSON format
            with open(str(file_path), 'r', encoding='utf-8') as f:
                demonstrations_list = json.load(f)
        
        # Convert list of dictionaries to list of ReasoningDemonstration objects
        demonstrations = [
            ReasoningDemonstration(
                id=demo_dict['id'],
                images=demo_dict['images'],
                messages=demo_dict['messages']
            )
            for demo_dict in demonstrations_list
        ]
        
        return cls(
            file_path=file_path,
            demonstrations=demonstrations,
            use_compression=is_compressed
        )
