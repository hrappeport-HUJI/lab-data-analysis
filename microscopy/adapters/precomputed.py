"""Import a single filtered plane or a raw/filtered pair by acquisition frame."""
import numpy as np

from . import mask_source, register_segmenter


class PrecomputedSegmenter:
    def input_paths(self, context, parameters):
        folder = parameters.get("labels_dir")
        if not folder:
            raise ValueError("The precomputed segmenter needs segmentation.labels_dir")
        return mask_source.input_paths(folder, context["field"], context["frame"],
                                       parameters.get("layout", "legacy"))

    def input_path(self, context, parameters):
        return self.input_paths(context, parameters)[-1]

    def preflight(self, records, parameters):
        if parameters.get("layout", "legacy") != "legacy":
            for record in records:
                mask_source.read_pair(self.input_paths(record, parameters), record["shape"],
                                      parameters["layout"])

    def segment_pair(self, image, *, context, parameters):
        return mask_source.read_pair(self.input_paths(context, parameters), np.shape(image),
                                     parameters.get("layout", "legacy"),
                                     int(parameters.get("min_area_px", 0)))

    def segment(self, image, *, context, parameters):
        return self.segment_pair(image, context=context, parameters=parameters).labels_filtered


register_segmenter("precomputed", PrecomputedSegmenter)
