from maya import cmds

if not cmds.about(batch=True):
    cmds.evalDeferred(
        "from tapipeline_bootstrap import bootstrap; bootstrap.run()",
        lowestPriority=True,
    )
