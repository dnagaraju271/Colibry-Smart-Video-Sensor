import tensorflow as tf
from grid_target_utils import GRID_ROWS, GRID_COLS
from train_diverse_160_giou import GIOU_WEIGHT

def hard_negative_giou_detection_loss(y_true, y_pred):
    obj = y_true[..., 0]
    logits = y_pred[..., 0]

    bce = tf.nn.sigmoid_cross_entropy_with_logits(
        labels=obj, logits=logits
    )

    # Average positive-cell loss for each image.
    pos_count = tf.reduce_sum(obj, axis=[1, 2])
    pos_loss = (
        tf.reduce_sum(bce * obj, axis=[1, 2])
        / tf.maximum(pos_count, 1.0)
    )

    # Select the highest-loss negative cells in each image.
    # This explicitly emphasizes backgrounds that look like people.
    def hard_negative_loss_for_image(inputs):
        image_bce, image_obj = inputs
        image_bce = tf.reshape(image_bce, [-1])
        image_obj = tf.reshape(image_obj, [-1])

        negative_losses = tf.boolean_mask(
            image_bce, image_obj < 0.5
        )

        positive_count = tf.reduce_sum(image_obj)
        k = tf.maximum(
            tf.cast(positive_count * 3.0, tf.int32), 32
        )
        k = tf.minimum(k, 128)
        k = tf.minimum(k, tf.size(negative_losses))

        hardest = tf.math.top_k(
            negative_losses, k=k, sorted=False
        ).values
        return tf.reduce_mean(hardest)

    hard_neg_loss = tf.map_fn(
        hard_negative_loss_for_image,
        (bce, obj),
        fn_output_signature=tf.float32,
    )

    objectness_loss = tf.reduce_mean(
        pos_loss + 1.5 * hard_neg_loss
    )

    true_v = y_true[..., 1:5]
    pred_v = tf.sigmoid(y_pred[..., 1:5])

    rows = tf.cast(tf.range(GRID_ROWS)[None, :, None], tf.float32)
    cols = tf.cast(tf.range(GRID_COLS)[None, None, :], tf.float32)

    tx = (cols + true_v[..., 0]) / GRID_COLS
    ty = (rows + true_v[..., 1]) / GRID_ROWS
    tw, th = true_v[..., 2], true_v[..., 3]

    px = (cols + pred_v[..., 0]) / GRID_COLS
    py = (rows + pred_v[..., 1]) / GRID_ROWS
    pw, ph = pred_v[..., 2], pred_v[..., 3]

    tx1 = tf.clip_by_value(tx - tw / 2, 0.0, 1.0)
    ty1 = tf.clip_by_value(ty - th / 2, 0.0, 1.0)
    tx2 = tf.clip_by_value(tx + tw / 2, 0.0, 1.0)
    ty2 = tf.clip_by_value(ty + th / 2, 0.0, 1.0)

    px1 = tf.clip_by_value(px - pw / 2, 0.0, 1.0)
    py1 = tf.clip_by_value(py - ph / 2, 0.0, 1.0)
    px2 = tf.clip_by_value(px + pw / 2, 0.0, 1.0)
    py2 = tf.clip_by_value(py + ph / 2, 0.0, 1.0)

    intersection_w = tf.maximum(
        tf.minimum(tx2, px2) - tf.maximum(tx1, px1), 0.0
    )
    intersection_h = tf.maximum(
        tf.minimum(ty2, py2) - tf.maximum(ty1, py1), 0.0
    )
    intersection = intersection_w * intersection_h

    area_true = (tx2 - tx1) * (ty2 - ty1)
    area_pred = (px2 - px1) * (py2 - py1)
    union = area_true + area_pred - intersection
    iou = intersection / (union + 1e-7)

    enclosing_x1 = tf.minimum(tx1, px1)
    enclosing_y1 = tf.minimum(ty1, py1)
    enclosing_x2 = tf.maximum(tx2, px2)
    enclosing_y2 = tf.maximum(ty2, py2)
    enclosing_area = (
        (enclosing_x2 - enclosing_x1)
        * (enclosing_y2 - enclosing_y1)
    )

    giou = iou - (
        (enclosing_area - union) / (enclosing_area + 1e-7)
    )

    positive_count = tf.maximum(tf.reduce_sum(obj), 1.0)
    giou_loss = tf.reduce_sum((1.0 - giou) * obj) / positive_count

    # Retain a coordinate regression term as well.
    error = tf.abs(pred_v - true_v)
    delta = 0.1
    huber = tf.where(
        error <= delta,
        0.5 * tf.square(error),
        delta * (error - 0.5 * delta),
    )
    coordinate_count = tf.maximum(tf.reduce_sum(obj) * 4.0, 1.0)
    coordinate_loss = tf.reduce_sum(
        huber * obj[..., None]
    ) / coordinate_count

    return (
        objectness_loss
        + GIOU_WEIGHT * giou_loss
        + coordinate_loss
    )
